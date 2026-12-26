//! `bare xray`: which tokens the drafter guessed and which the target wrote, as they stream.
//!
//! One thread per server reads `/xray/v1/stream`. `App` turns those events and the keys into
//! screens; it knows no sockets, terminal or clock, so tests can drive it.

use std::collections::VecDeque;
use std::env;
use std::io::{self, BufRead, BufReader, IsTerminal, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use bare_server::xray::{TokenChannel, TokenSource, XrayEvent, XrayToken, XRAY_STREAM_PATH};
use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;
use unicode_width::UnicodeWidthChar;

use crate::chat_cli::HttpConnection;
use crate::monitor_cli::{
    clean_label, discover_local_servers, short_name, RestoreTerminal, PROBE_TIMEOUT,
};
use crate::parse_str_flag;
use crate::theme::{
    self, clip, group, width, Ink, Rgb, ThemeName, Tone, ACCENT, ACCENT_BOLD, FG, MUTED, RULE,
    STRONG, WARN,
};

const HELP: &str = "\
USAGE
    bare xray [--url <http://host:port>] [--api-key <key>] [--no-color] [--theme <dark|light>]

Watch speculative decoding live. bare xray attaches to running bare servers,
whichever client they answer, and colours each token by its origin: the
target model, a drafter (DFlash-2, DSpark, MTP, SoloSpec) or a lookup of
earlier text. The words after the cursor are the draft that waits for the
target's verdict.

Without --url it finds servers on 127.0.0.1:8080-8089 and follows the one
that starts to generate. --api-key, else BARE_API_KEY, is sent if set.

KEYS
    ←/→ m 1-9   Stay on one server        a   Follow all servers again
    l           Next lane                 h   Hide or show thinking
    ↑/↓ PgUp/Dn Scroll                    t   Dark or light theme (saved)
    r           Replay the last reply     q   Quit

IN A REPLAY
    Space       Pause or go on            -/+ Speed
    ←/→         Step while paused         Esc Back to live";

const FRAME: Duration = Duration::from_millis(33);
const GLOW: Duration = Duration::from_millis(250);
const DISCOVER_INTERVAL: Duration = Duration::from_secs(5);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(2);
/// The server sends a heartbeat every second.
const READ_TIMEOUT: Duration = Duration::from_secs(5);
const BACKOFF: [u64; 5] = [500, 1000, 2000, 4000, 8000];
/// Rounds kept for a replay.
const RECORD: usize = 4096;
/// Tokens kept for scrolling back.
const TEXT: usize = 65_536;
/// Server time over which the live speed is measured.
const RATE_WINDOW_MS: u64 = 2000;
/// Events that may wait so that a draft is on screen for one frame.
const PATIENCE: usize = 8;
const SPEEDS: [f64; 4] = [0.1, 0.25, 0.5, 1.0];
/// One beat of a replayed round at full speed.
const BEAT: f64 = 0.1;
const SOURCES: [TokenSource; 6] = [
    TokenSource::Dflash2,
    TokenSource::Dspark,
    TokenSource::Mtp,
    TokenSource::Solospec,
    TokenSource::Lookup,
    TokenSource::Target,
];

fn source_name(source: TokenSource) -> &'static str {
    match source {
        TokenSource::Target => "Target",
        TokenSource::Dflash2 => "DFlash-2",
        TokenSource::Dspark => "DSpark",
        TokenSource::Lookup => "Lookup",
        TokenSource::Mtp => "MTP",
        TokenSource::Solospec => "SoloSpec",
    }
}

fn source_style(ink: &Ink, source: TokenSource) -> Style {
    let light = ink.palette.name == ThemeName::Light;
    let rgb = match source {
        TokenSource::Target => return ink.style(FG),
        TokenSource::Dflash2 | TokenSource::Dspark => return ink.style(ACCENT),
        TokenSource::Lookup if light => Rgb(16, 138, 92),
        TokenSource::Lookup => Rgb(52, 211, 153),
        TokenSource::Mtp | TokenSource::Solospec if light => Rgb(124, 58, 237),
        TokenSource::Mtp | TokenSource::Solospec => Rgb(192, 132, 252),
    };
    match ink.color {
        true => ink.style(FG).fg(ink.depth.color(rgb)),
        false => ink.style(FG),
    }
}

fn modified(ink: &Ink, tone: Tone, modifier: Modifier) -> Style {
    let style = ink.style(tone);
    if ink.color {
        style.add_modifier(modifier)
    } else {
        style
    }
}

fn ghost_style(ink: &Ink) -> Style {
    modified(ink, MUTED, Modifier::ITALIC | Modifier::DIM)
}

// ---------------------------------------------------------------------------
// Options and connections
// ---------------------------------------------------------------------------

#[derive(Debug, PartialEq)]
struct Options {
    url: Option<String>,
    api_key: Option<String>,
    color: bool,
}

/// `None` means --help was printed. `--theme` is taken before.
fn parse_options(args: &[String]) -> Result<Option<Options>, String> {
    let mut options = Options {
        url: None,
        api_key: None,
        color: true,
    };
    let mut i = 0;
    while let Some(flag) = args.get(i) {
        match flag.as_str() {
            "--url" => options.url = Some(parse_str_flag(args, &mut i, flag)?),
            "--api-key" => options.api_key = Some(parse_str_flag(args, &mut i, flag)?),
            "--no-color" => options.color = false,
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(None);
            }
            _ => return Err(format!("unexpected argument for `bare xray`: {flag}")),
        }
        i += 1;
    }
    options.api_key = options.api_key.or_else(|| env::var("BARE_API_KEY").ok());
    options.color &= env::var_os("NO_COLOR").is_none();
    Ok(Some(options))
}

enum Net {
    /// A server was found. The model is a label until its `Hello`.
    Found {
        url: String,
        model: Option<String>,
    },
    Event {
        url: String,
        event: XrayEvent,
    },
    Lost {
        url: String,
        error: String,
    },
}

/// Reads one stream until it fails. `Err(None)` if nobody listens any more.
fn read_stream(
    url: &str,
    api_key: Option<&str>,
    out: &mpsc::Sender<Net>,
) -> Result<(), Option<String>> {
    let text = |error: io::Error| Some(error.to_string());
    let connection = HttpConnection::new(
        url,
        api_key.map(str::to_owned),
        READ_TIMEOUT,
        CONNECT_TIMEOUT,
    )?;
    let host = connection.host().trim_matches(['[', ']']).to_owned();
    let address = (host.as_str(), connection.port())
        .to_socket_addrs()
        .map_err(text)?
        .next()
        .ok_or_else(|| Some("the host has no address".to_owned()))?;
    let mut stream = TcpStream::connect_timeout(&address, CONNECT_TIMEOUT).map_err(text)?;
    stream.set_read_timeout(Some(READ_TIMEOUT)).map_err(text)?;
    stream
        .set_write_timeout(Some(CONNECT_TIMEOUT))
        .map_err(text)?;
    let auth = api_key
        .filter(|key| !key.is_empty())
        .map_or_else(String::new, |key| {
            format!("Authorization: Bearer {key}\r\n")
        });
    let authority = connection.authority();
    let request = format!(
        "GET {XRAY_STREAM_PATH} HTTP/1.1\r\nHost: {authority}\r\n{auth}Accept: text/event-stream\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(request.as_bytes()).map_err(text)?;
    read_events(BufReader::new(stream), &mut |event| {
        out.send(Net::Event {
            url: url.to_owned(),
            event,
        })
        .is_ok()
    })
}

fn read_events(
    mut reader: impl BufRead,
    send: &mut dyn FnMut(XrayEvent) -> bool,
) -> Result<(), Option<String>> {
    let mut line = String::new();
    let mut next = |line: &mut String| match reader.read_line(line) {
        Ok(0) => Err(Some("the server closed the stream".to_owned())),
        Ok(_) => Ok(()),
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
            ) =>
        {
            Err(Some("the server went silent".to_owned()))
        }
        Err(error) => Err(Some(error.to_string())),
    };
    next(&mut line)?;
    match line.split_whitespace().nth(1) {
        Some("200") => {}
        Some("401") => return Err(Some("the server wants an API key (--api-key)".into())),
        Some("404") => return Err(Some("this server is too old for bare xray".into())),
        Some("429") => return Err(Some("too many bare xray watchers".into())),
        _ => {
            return Err(Some(format!(
                "unexpected reply: {}",
                clean_label(line.trim())
            )))
        }
    }
    loop {
        line.clear();
        next(&mut line)?;
        // Headers and blank lines have no such prefix. Skip events of newer servers.
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if serde_json::from_str(data).is_ok_and(|event| !send(event)) {
            return Err(None);
        }
    }
}

/// Keeps one server's stream open for as long as the screen lives.
fn follow(url: String, api_key: Option<String>, out: mpsc::Sender<Net>) {
    let mut failures = 0;
    loop {
        let started = Instant::now();
        let Err(Some(error)) = read_stream(&url, api_key.as_deref(), &out) else {
            return;
        };
        if out
            .send(Net::Lost {
                url: url.clone(),
                error,
            })
            .is_err()
        {
            return;
        }
        if started.elapsed() > READ_TIMEOUT {
            failures = 0;
        }
        std::thread::sleep(Duration::from_millis(
            BACKOFF[failures.min(BACKOFF.len() - 1)],
        ));
        failures += 1;
    }
}

fn connect(
    url: Option<String>,
    api_key: Option<String>,
    out: mpsc::Sender<Net>,
) -> Result<(), String> {
    let spawn = |url: String, model: Option<String>| -> Result<(), String> {
        let (api_key, out) = (api_key.clone(), out.clone());
        let _ = out.send(Net::Found {
            url: url.clone(),
            model,
        });
        std::thread::Builder::new()
            .name("bare-xray-stream".into())
            .spawn(move || follow(url, api_key, out))
            .map(drop)
            .map_err(|error| error.to_string())
    };
    if let Some(url) = url {
        let connection = HttpConnection::new(&url, api_key.clone(), READ_TIMEOUT, CONNECT_TIMEOUT)?;
        return spawn(connection.endpoint_url(), None);
    }
    let (key, out) = (api_key.clone(), out.clone());
    std::thread::Builder::new()
        .name("bare-xray-discover".into())
        .spawn(move || {
            let mut known: Vec<String> = Vec::new();
            loop {
                for target in discover_local_servers(key.as_deref(), PROBE_TIMEOUT) {
                    if known.contains(&target.url) {
                        continue;
                    }
                    known.push(target.url.clone());
                    let found = Net::Found {
                        url: target.url.clone(),
                        model: target.model,
                    };
                    let (url, key, events) = (target.url, key.clone(), out.clone());
                    if out.send(found).is_err() {
                        return;
                    }
                    std::thread::spawn(move || follow(url, key, events));
                }
                std::thread::sleep(DISCOVER_INTERVAL);
            }
        })
        .map(drop)
        .map_err(|error| error.to_string())
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Piece {
    token: XrayToken,
    at: Duration,
}

#[derive(Clone, Debug, Default)]
struct RecordedRound {
    round: u64,
    draft: Vec<String>,
    tokens: Vec<XrayToken>,
    proposed: usize,
    rejected: Option<String>,
}

impl RecordedRound {
    fn accepted(&self) -> usize {
        self.tokens
            .iter()
            .filter(|token| token.source != TokenSource::Target)
            .count()
    }
}

/// One reply.
#[derive(Clone, Debug, Default)]
struct Turn {
    request_id: u64,
    lane: usize,
    prompt: usize,
    cached: usize,
    prefilled: usize,
    text: VecDeque<Piece>,
    ghost: Vec<String>,
    rounds: VecDeque<RecordedRound>,
    /// Tokens by `SOURCES`.
    counts: [usize; SOURCES.len()],
    passes: usize,
    /// Tokens of the latest rounds by server time.
    recent: VecDeque<(u64, usize)>,
    power_mw: Option<u32>,
    speed: Option<f64>,
    ended: Option<String>,
}

impl Turn {
    fn push(&mut self, round: RecordedRound, ts_ms: u64, now: Duration) {
        for token in &round.tokens {
            let slot = SOURCES
                .iter()
                .position(|&source| source == token.source)
                .unwrap();
            self.counts[slot] += 1;
            self.text.push_back(Piece {
                token: token.clone(),
                at: now,
            });
        }
        while self.text.len() > TEXT {
            self.text.pop_front();
        }
        self.passes += 1;
        self.recent.push_back((ts_ms, round.tokens.len()));
        while self
            .recent
            .front()
            .is_some_and(|&(at, _)| at + RATE_WINDOW_MS < ts_ms)
        {
            self.recent.pop_front();
        }
        if self.rounds.len() == RECORD {
            self.rounds.pop_front();
        }
        self.rounds.push_back(round);
        self.ghost.clear();
    }

    fn total(&self) -> usize {
        self.counts.iter().sum()
    }

    /// The server's figure once the reply is over, else that of the last two seconds.
    fn tok_s(&self) -> Option<f64> {
        if self.ended.is_some() {
            return self.speed;
        }
        let (first, last) = (self.recent.front()?.0, self.recent.back()?.0);
        // The first round only opens the interval.
        let tokens: usize = self.recent.iter().skip(1).map(|&(_, tokens)| tokens).sum();
        (last > first).then(|| tokens as f64 * 1000. / (last - first) as f64)
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Link {
    Connecting,
    Up,
    Down(String),
}

struct Server {
    url: String,
    model: String,
    instance: String,
    link: Link,
    active: Vec<Turn>,
    last: Option<Turn>,
    /// Request and lane on screen while it is active.
    focus: Option<(u64, usize)>,
    power_mw: Option<u32>,
}

impl Server {
    fn turn(&self) -> Option<&Turn> {
        self.active_index()
            .map(|i| &self.active[i])
            .or(self.last.as_ref())
    }

    fn active_index(&self) -> Option<usize> {
        let focus = self.focus;
        self.active
            .iter()
            .position(|turn| Some((turn.request_id, turn.lane)) == focus)
            .or_else(|| self.active.len().checked_sub(1))
    }

    /// The turn of an event. A watcher that came late may not have seen its start.
    fn active_turn(&mut self, request_id: u64, lane: usize) -> &mut Turn {
        let i = self
            .active
            .iter()
            .position(|turn| (turn.request_id, turn.lane) == (request_id, lane));
        let i = i.unwrap_or_else(|| {
            self.active.push(Turn {
                request_id,
                lane,
                ..Turn::default()
            });
            self.active.len() - 1
        });
        if self.active.len() == 1 {
            self.focus = Some((request_id, lane));
        }
        &mut self.active[i]
    }

    fn end(&mut self, i: usize, reason: &str, speed: Option<f64>) {
        let mut turn = self.active.remove(i);
        turn.ghost.clear();
        turn.speed = speed.or_else(|| turn.tok_s());
        turn.ended = Some(reason.to_owned());
        if !turn.rounds.is_empty() || self.last.is_none() {
            self.last = Some(turn);
        }
    }

    /// Without a connection nobody tells how the replies went on.
    fn interrupt(&mut self) {
        while !self.active.is_empty() {
            self.end(0, "disconnected", None);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Beat {
    Draft,
    Verify,
    Commit,
}

struct Replay {
    rounds: Vec<RecordedRound>,
    at: usize,
    beat: Beat,
    /// Part of the beat that has passed.
    progress: f64,
    speed: usize,
    paused: bool,
}

impl Replay {
    fn new(rounds: Vec<RecordedRound>) -> Self {
        Self {
            rounds,
            at: 0,
            beat: Beat::Draft,
            progress: 0.,
            speed: 1,
            paused: false,
        }
    }

    fn finished(&self) -> bool {
        self.at + 1 == self.rounds.len() && self.beat == Beat::Commit && self.progress >= 1.
    }

    fn advance(&mut self, elapsed: Duration) {
        if self.paused {
            return;
        }
        self.progress += elapsed.as_secs_f64() * SPEEDS[self.speed] / BEAT;
        while self.progress >= 1. {
            let left = self.progress - 1.;
            if !self.next() {
                self.progress = 1.;
                return;
            }
            self.progress = left;
        }
    }

    /// Starts the next beat, if there is one.
    fn next(&mut self) -> bool {
        (self.at, self.beat) = match self.beat {
            Beat::Draft => (self.at, Beat::Verify),
            Beat::Verify => (self.at, Beat::Commit),
            Beat::Commit if self.at + 1 < self.rounds.len() => (self.at + 1, Beat::Draft),
            Beat::Commit => return false,
        };
        self.progress = 0.;
        true
    }

    /// Shows the end of a neighboring beat.
    fn step(&mut self, forward: bool) {
        if forward {
            if self.progress >= 1. {
                self.next();
            }
        } else {
            (self.at, self.beat) = match self.beat {
                Beat::Draft if self.at == 0 => (0, Beat::Draft),
                Beat::Draft => (self.at - 1, Beat::Commit),
                Beat::Verify => (self.at, Beat::Draft),
                Beat::Commit => (self.at, Beat::Verify),
            };
        }
        self.progress = 1.;
    }

    fn round(&self) -> &RecordedRound {
        &self.rounds[self.at]
    }

    /// `n` items revealed one by one over the beat.
    fn revealed(&self, n: usize) -> usize {
        ((self.progress * n as f64).ceil() as usize).min(n)
    }

    /// Proposals whose verdict is known.
    fn verified(&self) -> usize {
        let round = self.round();
        let checks = round.accepted() + usize::from(round.rejected.is_some());
        match self.beat {
            Beat::Draft => 0,
            Beat::Verify => self.revealed(checks),
            Beat::Commit => checks,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Action {
    None,
    Quit,
    SaveTheme,
}

struct App {
    ink: Ink,
    servers: Vec<Server>,
    focus: usize,
    /// Follow the server that starts to generate.
    auto: bool,
    thinking: bool,
    /// Lines above the end of the text, and the tokens there were when scrolling began.
    scroll: usize,
    frozen: Option<usize>,
    page: usize,
    replay: Option<Replay>,
    notice: Option<(String, Duration)>,
    now: Duration,
}

impl App {
    fn new(ink: Ink) -> Self {
        Self {
            ink,
            servers: Vec::new(),
            focus: 0,
            auto: true,
            thinking: true,
            scroll: 0,
            frozen: None,
            page: 10,
            replay: None,
            notice: None,
            now: Duration::ZERO,
        }
    }

    fn server(&self) -> Option<&Server> {
        self.servers.get(self.focus)
    }

    fn turn(&self) -> Option<&Turn> {
        self.server()?.turn()
    }

    fn tick(&mut self, now: Duration) {
        let elapsed = now.saturating_sub(self.now);
        self.now = now;
        if let Some(replay) = &mut self.replay {
            replay.advance(elapsed);
        }
        if self.notice.as_ref().is_some_and(|&(_, until)| until <= now) {
            self.notice = None;
        }
    }

    fn say(&mut self, text: impl Into<String>) {
        self.notice = Some((text.into(), self.now + Duration::from_secs(3)));
    }

    fn unscroll(&mut self) {
        (self.scroll, self.frozen) = (0, None);
    }

    fn show(&mut self, server: usize) {
        if server != self.focus && server < self.servers.len() {
            self.focus = server;
            self.unscroll();
        }
    }

    /// Returns whether a draft is now on screen that the next event may replace.
    fn receive(&mut self, net: Net) -> bool {
        let url = match &net {
            Net::Found { url, .. } | Net::Event { url, .. } | Net::Lost { url, .. } => url.clone(),
        };
        let i = self
            .servers
            .iter()
            .position(|server| server.url == url)
            .unwrap_or_else(|| {
                let shown = self
                    .servers
                    .get(self.focus)
                    .map(|server| server.url.clone());
                self.servers.push(Server {
                    model: url.trim_start_matches("http://").to_owned(),
                    url,
                    instance: String::new(),
                    link: Link::Connecting,
                    active: Vec::new(),
                    last: None,
                    focus: None,
                    power_mw: None,
                });
                let last = self.servers.last().unwrap().url.clone();
                self.servers
                    .sort_by(|a, b| (a.url.len(), &a.url).cmp(&(b.url.len(), &b.url)));
                let find = |url: &str| {
                    self.servers
                        .iter()
                        .position(|server| server.url == url)
                        .unwrap()
                };
                self.focus = shown.map_or(0, |url| find(&url));
                find(&last)
            });
        match net {
            Net::Found { model, .. } => {
                if let Some(model) = model {
                    self.servers[i].model = short_name(&clean_label(&model));
                }
                false
            }
            Net::Lost { error, .. } => {
                self.servers[i].interrupt();
                self.servers[i].link = Link::Down(clean_label(&error));
                false
            }
            Net::Event { event, .. } => self.event(i, event),
        }
    }

    fn event(&mut self, i: usize, event: XrayEvent) -> bool {
        let now = self.now;
        let shown = i == self.focus && self.replay.is_none();
        let server = &mut self.servers[i];
        server.link = Link::Up;
        match event {
            XrayEvent::Hello {
                instance_id,
                model,
                gpu_power_mw,
            } => {
                // Requests that went on without us, or died with the old server.
                server.interrupt();
                if instance_id != server.instance {
                    server.instance = instance_id;
                }
                server.model = short_name(&clean_label(&model));
                server.power_mw = gpu_power_mw;
            }
            XrayEvent::Heartbeat { gpu_power_mw, .. } => server.power_mw = gpu_power_mw,
            XrayEvent::RequestStart {
                request_id,
                lane,
                prompt_tokens,
                cached_tokens,
                ..
            } => {
                let turn = server.active_turn(request_id, lane);
                (turn.prompt, turn.cached) = (prompt_tokens, cached_tokens);
                let fresh = server.active.len() == 1;
                if self.auto {
                    self.show(i);
                }
                if fresh && i == self.focus {
                    self.unscroll();
                }
            }
            XrayEvent::Prefill {
                request_id,
                lane,
                tokens,
                ..
            } => {
                server.active_turn(request_id, lane).prefilled += tokens;
            }
            XrayEvent::Draft {
                request_id,
                lane,
                tokens,
                ..
            } => {
                server.active_turn(request_id, lane).ghost = tokens;
                let focused = server.active_index().map(|at| &server.active[at]);
                return shown
                    && focused
                        .is_some_and(|turn| (turn.request_id, turn.lane) == (request_id, lane));
            }
            XrayEvent::Round {
                request_id,
                lane,
                round,
                tokens,
                proposed,
                rejected_text,
                gpu_power_mw,
                ts_ms,
                ..
            } => {
                server.power_mw = gpu_power_mw.or(server.power_mw);
                let turn = server.active_turn(request_id, lane);
                turn.power_mw = gpu_power_mw;
                let draft = std::mem::take(&mut turn.ghost);
                let recorded = RecordedRound {
                    round,
                    draft,
                    tokens,
                    proposed,
                    rejected: rejected_text,
                };
                turn.push(recorded, ts_ms, now);
            }
            XrayEvent::RequestEnd {
                request_id,
                lane,
                finish_reason,
                decode_tok_s,
                ..
            } => {
                let key = (request_id, lane);
                if let Some(at) = server
                    .active
                    .iter()
                    .position(|turn| (turn.request_id, turn.lane) == key)
                {
                    server.end(at, &clean_label(&finish_reason), decode_tok_s);
                }
            }
        }
        false
    }

    /// Whether the screen changes without any event or key.
    fn animated(&self) -> bool {
        let glowing = |turn: &Turn| {
            turn.text
                .back()
                .is_some_and(|piece| self.now.saturating_sub(piece.at) < GLOW + 2 * FRAME)
        };
        self.notice.is_some()
            || self
                .replay
                .as_ref()
                .is_some_and(|replay| !replay.paused && !replay.finished())
            || self
                .turn()
                .is_some_and(|turn| turn.ended.is_none() || glowing(turn))
    }

    fn key(&mut self, code: KeyCode) -> Action {
        if code == KeyCode::Char('q') {
            return Action::Quit;
        }
        if code == KeyCode::Char('t') {
            self.ink = Ink {
                palette: self.ink.palette.name.toggled().palette(),
                ..self.ink
            };
            return Action::SaveTheme;
        }
        if code == KeyCode::Char('h') {
            self.thinking = !self.thinking;
            return Action::None;
        }
        if let Some(replay) = &mut self.replay {
            match code {
                KeyCode::Esc | KeyCode::Char('r') => {
                    self.replay = None;
                    self.unscroll();
                }
                KeyCode::Char(' ') if replay.finished() => {
                    *replay = Replay {
                        speed: replay.speed,
                        ..Replay::new(std::mem::take(&mut replay.rounds))
                    };
                }
                KeyCode::Char(' ') => replay.paused = !replay.paused,
                KeyCode::Char('-' | '_') => replay.speed = replay.speed.saturating_sub(1),
                KeyCode::Char('+' | '=') => replay.speed = (replay.speed + 1).min(SPEEDS.len() - 1),
                KeyCode::Left if replay.paused => replay.step(false),
                KeyCode::Right if replay.paused => replay.step(true),
                _ => {}
            }
            return Action::None;
        }
        let servers = self.servers.len();
        match code {
            KeyCode::Esc => return Action::Quit,
            KeyCode::Char('r') => match self.server().and_then(|server| server.last.as_ref()) {
                Some(turn) if !turn.rounds.is_empty() => {
                    self.replay = Some(Replay::new(turn.rounds.iter().cloned().collect()));
                    self.unscroll();
                }
                _ => self.say("no finished reply to replay yet"),
            },
            KeyCode::Char('a') => {
                self.auto = true;
                if let Some(busy) = self
                    .servers
                    .iter()
                    .position(|server| !server.active.is_empty())
                {
                    if self.server().is_some_and(|server| server.active.is_empty()) {
                        self.show(busy);
                    }
                }
            }
            KeyCode::Right | KeyCode::Char('m') if servers > 0 => {
                self.pin((self.focus + 1) % servers)
            }
            KeyCode::Left if servers > 0 => self.pin((self.focus + servers - 1) % servers),
            KeyCode::Char(c @ '1'..='9') => {
                let server = c as usize - '1' as usize;
                if server < servers {
                    self.pin(server);
                }
            }
            KeyCode::Char('l') => {
                let Some(server) = self.servers.get_mut(self.focus) else {
                    return Action::None;
                };
                match server.active_index() {
                    Some(at) if server.active.len() > 1 => {
                        let turn = &server.active[(at + 1) % server.active.len()];
                        server.focus = Some((turn.request_id, turn.lane));
                        self.unscroll();
                    }
                    _ => self.say("only one lane is active"),
                }
            }
            KeyCode::Up => self.scroll_by(1),
            KeyCode::Down => self.scroll_by(-1),
            KeyCode::PageUp => self.scroll_by(self.page as isize),
            KeyCode::PageDown => self.scroll_by(-(self.page as isize)),
            KeyCode::End => self.unscroll(),
            _ => {}
        }
        Action::None
    }

    fn pin(&mut self, server: usize) {
        self.auto = false;
        self.show(server);
    }

    /// The text on screen stays while the reply goes on below.
    fn scroll_by(&mut self, lines: isize) {
        self.scroll = self.scroll.saturating_add_signed(lines);
        if self.scroll == 0 {
            self.frozen = None;
        } else if self.frozen.is_none() {
            self.frozen = self.turn().map(|turn| turn.text.len());
        }
    }
}

// ---------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------

/// Styled text on one line.
#[derive(Clone, Default)]
struct Runs(Vec<(String, Style)>);

impl Runs {
    fn text(mut self, text: impl Into<String>, style: Style) -> Self {
        self.add(text, style);
        self
    }

    fn add(&mut self, text: impl Into<String>, style: Style) {
        let text = text.into();
        if !text.is_empty() {
            self.0.push((text, style));
        }
    }

    fn width(&self) -> usize {
        self.0.iter().map(|(text, _)| width(text)).sum()
    }

    /// Cuts at `max` columns.
    fn clipped(self, max: usize) -> Self {
        let mut left = max;
        let mut out = Self::default();
        for (text, style) in self.0 {
            let w = width(&text);
            if w <= left {
                left -= w;
                out.add(text, style);
            } else {
                out.add(clip(&text, left), style);
                break;
            }
        }
        out
    }

    /// `other` at the right end of `total` columns, or nothing of it if there is no room.
    fn right(self, other: Runs, total: usize, base: Style) -> Self {
        let used = self.width() + other.width();
        if used + 1 > total {
            return self.clipped(total);
        }
        let mut out = self.text(" ".repeat(total - used), base);
        out.0.extend(other.0);
        out
    }

    fn line(self) -> Line<'static> {
        Line::from(
            self.0
                .into_iter()
                .map(|(text, style)| Span::styled(text, style))
                .collect::<Vec<_>>(),
        )
    }
}

/// Breaks text at spaces, or inside words that are longer than a line.
struct Wrap {
    max: usize,
    lines: Vec<Vec<(char, Style)>>,
    used: usize,
}

impl Wrap {
    fn new(max: usize) -> Self {
        Self {
            max: max.max(2),
            lines: vec![Vec::new()],
            used: 0,
        }
    }

    fn push(&mut self, text: &str, style: Style) {
        for ch in text.chars() {
            match ch {
                '\n' => {
                    self.lines.push(Vec::new());
                    self.used = 0;
                }
                '\t' => (0..4).for_each(|_| self.put(' ', 1, style)),
                ch => {
                    // Control characters have no width. They would confuse the terminal.
                    if let Some(w) = ch.width() {
                        self.put(ch, w, style);
                    }
                }
            }
        }
    }

    fn put(&mut self, ch: char, w: usize, style: Style) {
        if self.used + w > self.max {
            if ch == ' ' {
                // The break replaces it.
                self.lines.push(Vec::new());
                self.used = 0;
                return;
            }
            let line = self.lines.last_mut().unwrap();
            let word = line
                .iter()
                .rposition(|&(ch, _)| ch == ' ')
                .map(|space| line.split_off(space + 1));
            let word = word.unwrap_or_default();
            self.used = word.iter().map(|(ch, _)| ch.width().unwrap_or(0)).sum();
            self.lines.push(word);
        }
        self.used += w;
        self.lines.last_mut().unwrap().push((ch, style));
    }

    fn runs(self) -> Vec<Runs> {
        self.lines
            .into_iter()
            .map(|line| {
                let mut runs = Runs::default();
                for (ch, style) in line {
                    match runs.0.last_mut() {
                        Some((text, last)) if *last == style => text.push(ch),
                        _ => runs.0.push((ch.to_string(), style)),
                    }
                }
                runs
            })
            .collect()
    }
}

/// A token as one word on a status line.
fn word(text: &str) -> String {
    let text = text.trim_matches(' ').replace('\n', "⏎").replace('\t', "⇥");
    match clean_label(&text) {
        text if text.is_empty() => "␣".into(),
        text => clip(&text, 20),
    }
}

impl App {
    fn token_style(&self, token: &XrayToken, fresh: bool) -> Style {
        let mut style = source_style(&self.ink, token.source);
        if token.channel == TokenChannel::Reasoning && self.ink.color {
            style = style.add_modifier(Modifier::DIM);
        }
        if fresh {
            style = style.add_modifier(Modifier::BOLD);
        }
        style
    }

    fn rejected(&self, text: &str) -> (String, Style) {
        let style = modified(&self.ink, WARN, Modifier::CROSSED_OUT);
        (
            if self.ink.color {
                text.to_owned()
            } else {
                format!("~~{text}~~")
            },
            style,
        )
    }

    fn screen(&mut self, w: usize, h: usize) -> Vec<Line<'static>> {
        let mut lines = vec![self.header(w).line(), self.tabs(w).line()];
        let strip = self.strip(w);
        let body = h.saturating_sub(lines.len() + strip.len());
        self.page = body.max(2) - 1;
        let mut center = self.center(w, body);
        center.truncate(body);
        center.resize(body, Runs::default());
        lines.extend(center.into_iter().map(Runs::line));
        lines.extend(strip.into_iter().map(|runs| runs.clipped(w).line()));
        lines.truncate(h);
        lines
    }

    fn header(&self, w: usize) -> Runs {
        let style = |tone| self.ink.style(tone);
        let model = self.server().map_or("no server", |server| &server.model);
        let left = Runs::default()
            .text("  BARE", style(STRONG))
            .text(" · ", style(MUTED))
            .text(clip(model, w.saturating_sub(48).max(12)), style(FG));
        let mut right = Runs::default();
        let (status, tone) = self.status();
        right.add(status, style(tone));
        if let Some(server) = self
            .server()
            .filter(|server| server.active.len() > 1 && self.replay.is_none())
        {
            let at = server.active_index().unwrap_or(0) + 1;
            right.add(
                format!("  [lane {at}/{}]", server.active.len()),
                style(MUTED),
            );
        }
        right.add("  [X-RAY]", style(ACCENT_BOLD));
        if self.auto && self.servers.len() > 1 {
            right.add(" [AUTO]", style(MUTED));
        }
        right.add("  ", style(FG));
        left.right(right, w, style(FG))
    }

    fn status(&self) -> (String, Tone) {
        if let Some(replay) = &self.replay {
            let mark = if replay.finished() {
                "■"
            } else if replay.paused {
                "⏸"
            } else {
                "▶"
            };
            return (
                format!("{mark} REPLAY {}x", SPEEDS[replay.speed]),
                ACCENT_BOLD,
            );
        }
        let Some(server) = self.server() else {
            return ("○ searching".into(), MUTED);
        };
        match (
            &server.link,
            server.active_index().map(|i| &server.active[i]),
        ) {
            (Link::Connecting, _) => ("○ connecting".into(), MUTED),
            (Link::Down(_), _) => ("○ disconnected · retrying".into(), WARN),
            (Link::Up, Some(turn)) if turn.text.is_empty() => {
                let spin = ['◐', '◓', '◑', '◒'][self.now.as_millis() as usize / 150 % 4];
                (format!("{spin} prefilling"), ACCENT)
            }
            (Link::Up, Some(_)) => ("● live".into(), ACCENT_BOLD),
            (Link::Up, None) => ("● listening".into(), MUTED),
        }
    }

    /// The servers if there are several, else a divider.
    fn tabs(&self, w: usize) -> Runs {
        let mut tabs = Runs::default().text("  ", self.ink.style(FG));
        if self.servers.len() < 2 {
            return tabs.text("─".repeat(w.saturating_sub(4)), self.ink.style(RULE));
        }
        for (i, server) in self.servers.iter().enumerate() {
            let tone = if i == self.focus { STRONG } else { MUTED };
            let (dot, dot_tone) = match (&server.link, server.active.is_empty()) {
                (Link::Up, false) => ("●", ACCENT),
                (Link::Up, true) => ("○", MUTED),
                _ => ("×", WARN),
            };
            tabs.add(format!("{} ", i + 1), self.ink.style(tone));
            tabs.add(dot, self.ink.style(dot_tone));
            let mark = if i == self.focus {
                ("[", "]")
            } else {
                (" ", " ")
            };
            tabs.add(
                format!("{}{}{}  ", mark.0, clip(&server.model, 28), mark.1),
                self.ink.style(tone),
            );
        }
        tabs.clipped(w)
    }

    fn center(&self, w: usize, h: usize) -> Vec<Runs> {
        if let Some(replay) = &self.replay {
            return self.replay_text(replay, w, h);
        }
        match self.turn() {
            None => self.idle(w),
            Some(turn) if turn.text.is_empty() && turn.ended.is_none() => self.prefill_bar(turn, w),
            Some(turn) => self.reply(turn, w, h),
        }
    }

    fn idle(&self, w: usize) -> Vec<Runs> {
        let style = |tone| self.ink.style(tone);
        let line = |text: &str, tone| {
            Runs::default()
                .text(format!("  {text}"), style(tone))
                .clipped(w)
        };
        let mut lines = vec![Runs::default()];
        if self.servers.is_empty() {
            lines.push(line(
                "Looking for bare servers on 127.0.0.1:8080–8089…",
                STRONG,
            ));
            lines.push(line("Start one with: bare serve <model>", MUTED));
            return lines;
        }
        lines.push(line(
            "Listening. Send a request from any client to see it decode.",
            STRONG,
        ));
        lines.push(Runs::default());
        for (i, server) in self.servers.iter().enumerate() {
            let (state, tone) = match &server.link {
                Link::Connecting => ("connecting".to_owned(), MUTED),
                Link::Up if server.active.is_empty() => ("ready".to_owned(), ACCENT),
                Link::Up => ("generating".to_owned(), ACCENT),
                Link::Down(error) => (error.clone(), WARN),
            };
            let row = Runs::default()
                .text(format!("  {}  ", i + 1), style(MUTED))
                .text(format!("{:<32} ", clip(&server.model, 32)), style(FG))
                .text(
                    format!("{}  ", server.url.trim_start_matches("http://")),
                    style(MUTED),
                )
                .text(state, style(tone));
            lines.push(row.clipped(w));
        }
        lines
    }

    fn prefill_bar(&self, turn: &Turn, w: usize) -> Vec<Runs> {
        let done = (turn.cached + turn.prefilled).min(turn.prompt);
        let cells = w.saturating_sub(8).min(60);
        let filled = (cells * done).checked_div(turn.prompt).unwrap_or(0);
        let mut label = format!("  prefilling {} / {} tok", group(done), group(turn.prompt));
        if turn.cached > 0 {
            label += &format!(" · {} from cache", group(turn.cached));
        }
        let bar = Runs::default()
            .text("  ", self.ink.style(FG))
            .text("━".repeat(filled), self.ink.style(ACCENT))
            .text(
                if self.ink.color { "━" } else { "─" }.repeat(cells - filled),
                self.ink.style(RULE),
            );
        let label = Runs::default().text(label, self.ink.style(FG)).clipped(w);
        vec![Runs::default(), label, bar]
    }

    /// The last `h` lines of what `write` adds to `text`, or those above if scrolled.
    fn wrapped<'a>(
        &self,
        text: impl DoubleEndedIterator<Item = (&'a XrayToken, bool)> + Clone,
        write: impl FnOnce(&mut Wrap),
        w: usize,
        h: usize,
    ) -> Vec<Runs> {
        let gutter = if w >= 50 { 8 } else { 2 };
        let visible = |token: &XrayToken| self.thinking || token.channel != TokenChannel::Reasoning;
        // Each line break starts afresh, so only the text after enough of them matters.
        let mut breaks = 0;
        let tail = text
            .clone()
            .rev()
            .take_while(|(token, _)| {
                let enough = breaks > h + self.scroll;
                breaks += if visible(token) {
                    token.text.matches('\n').count()
                } else {
                    0
                };
                !enough
            })
            .count();
        let total = text.clone().count();
        let mut wrap = Wrap::new(w.saturating_sub(gutter + 2));
        let mut hidden = false;
        let mut channel = None;
        for (token, fresh) in text.skip(total - tail) {
            if !visible(token) {
                if !std::mem::replace(&mut hidden, true) {
                    wrap.push("(thinking hidden)\n", ghost_style(&self.ink));
                }
                continue;
            }
            if token.text.is_empty() {
                continue;
            }
            // The markup between the channels is not part of the text.
            let from = channel.replace(token.channel);
            if from.is_some_and(|from| from != token.channel)
                && !wrap.lines.last().unwrap().is_empty()
            {
                wrap.push("\n", Style::default());
            }
            wrap.push(&token.text, self.token_style(token, fresh));
        }
        write(&mut wrap);
        let mut lines = wrap.runs();
        let end = lines
            .len()
            .saturating_sub(self.scroll)
            .max(h.min(lines.len()));
        let start = end.saturating_sub(h);
        lines.truncate(end);
        let labelled = start == 0 && tail == total;
        let lines = lines.split_off(start);
        lines
            .into_iter()
            .enumerate()
            .map(|(i, line)| {
                let label = if labelled && i == 0 && gutter == 8 {
                    "  BARE  "
                } else {
                    &"        "[..gutter]
                };
                let mut out = Runs::default().text(label, self.ink.style(ACCENT_BOLD));
                out.0.extend(line.0);
                out
            })
            .collect()
    }

    fn reply(&self, turn: &Turn, w: usize, h: usize) -> Vec<Runs> {
        let shown = self.frozen.unwrap_or(turn.text.len()).min(turn.text.len());
        let text = turn
            .text
            .range(..shown)
            .map(|piece| (&piece.token, self.now.saturating_sub(piece.at) < GLOW));
        let live = turn.ended.is_none() && self.frozen.is_none();
        let end = |wrap: &mut Wrap| {
            if live {
                wrap.push("▌", self.ink.style(ACCENT));
                wrap.push(&turn.ghost.concat(), ghost_style(&self.ink));
            }
        };
        self.wrapped(text, end, w, h)
    }

    fn replay_text(&self, replay: &Replay, w: usize, h: usize) -> Vec<Runs> {
        let round = replay.round();
        let accepted = round.accepted();
        let verified = replay.verified();
        // `VERIFY` colours the proposals one by one, `COMMIT` adds the target's token.
        let (solid, overriding) = match replay.beat {
            Beat::Draft => (0, false),
            Beat::Verify => (verified.min(accepted), false),
            Beat::Commit => {
                let flash = round.rejected.is_some() && replay.progress < 0.5;
                (if flash { accepted } else { round.tokens.len() }, flash)
            }
        };
        let committed = replay.beat == Beat::Commit;
        let past = replay.rounds[..replay.at]
            .iter()
            .flat_map(|round| &round.tokens)
            .map(|token| (token, false));
        let text = past.chain(round.tokens[..solid].iter().map(|token| (token, committed)));
        let rest = |wrap: &mut Wrap| {
            if overriding {
                let (text, style) = self.rejected(round.rejected.as_deref().unwrap_or_default());
                wrap.push(&text, style);
                wrap.push(" → ", self.ink.style(MUTED));
                if let Some(target) = round.tokens.get(accepted) {
                    wrap.push(&target.text, self.token_style(target, true));
                }
                return;
            }
            wrap.push("▌", self.ink.style(ACCENT));
            let mut ghost = round.draft.iter().skip(solid);
            match replay.beat {
                Beat::Draft => ghost
                    .take(replay.revealed(round.draft.len()))
                    .for_each(|text| wrap.push(text, ghost_style(&self.ink))),
                Beat::Verify => {
                    if verified > accepted {
                        let (text, style) =
                            self.rejected(round.rejected.as_deref().unwrap_or_default());
                        wrap.push(&text, style);
                        ghost.next();
                    }
                    ghost.for_each(|text| wrap.push(text, ghost_style(&self.ink)));
                }
                Beat::Commit => {}
            }
        };
        self.wrapped(text, rest, w, h)
    }

    /// The four rows about the engine, under a divider.
    fn strip(&self, w: usize) -> Vec<Runs> {
        let rule = Runs::default()
            .text("  ", self.ink.style(FG))
            .text("─".repeat(w.saturating_sub(4)), self.ink.style(RULE));
        let turn = self.turn();
        vec![
            rule,
            self.round_row(w),
            self.speed_row(turn, w),
            self.legend(turn),
            self.keys(),
        ]
    }

    fn round_row(&self, w: usize) -> Runs {
        let style = |tone| self.ink.style(tone);
        let live = self.turn().and_then(|turn| turn.rounds.back());
        let Some(round) = self.replay.as_ref().map(Replay::round).or(live) else {
            return Runs::default().text("  ROUND —", style(MUTED));
        };
        let accepted = round.accepted();
        let (verified, committed) = match &self.replay {
            Some(replay) => (replay.verified(), replay.beat == Beat::Commit),
            None => (usize::MAX, true),
        };
        let mut row = Runs::default().text(format!("  ROUND #{} ", round.round), style(STRONG));
        if let Some(replay) = &self.replay {
            let beat = match replay.beat {
                Beat::Draft => "DRAFT ",
                Beat::Verify => "VERIFY",
                Beat::Commit => "COMMIT",
            };
            row.add(format!(" {beat} "), style(ACCENT_BOLD));
        }
        // Keep room for the summary.
        let room = w.saturating_sub(row.width() + 60) / 4;
        let mut proposals = round
            .tokens
            .iter()
            .filter(|token| token.source != TokenSource::Target);
        for i in 0..accepted.min(room.max(3)) {
            let token = proposals.next().unwrap();
            if i < verified {
                row.add(" [✓]", source_style(&self.ink, token.source));
            } else {
                row.add(" [ ]", style(MUTED));
            }
        }
        if accepted > room.max(3) {
            row.add(" …", style(MUTED));
        }
        if round.rejected.is_some() {
            let known = verified > accepted;
            row.add(
                if known { " [✗]" } else { " [ ]" },
                style(if known { WARN } else { MUTED }),
            );
        }
        let target = round
            .tokens
            .last()
            .filter(|token| token.source == TokenSource::Target);
        if committed && target.is_some() {
            row.add(" [✦ TARGET]", style(STRONG));
        }
        if !committed {
            row.add(format!("  {} proposed", round.proposed), style(MUTED));
            return row;
        }
        let n = round.tokens.len();
        let plural = if n == 1 { "token" } else { "tokens" };
        let burst = n >= 8;
        row.add(
            format!("  +{n}{} {plural} in 1 pass", if burst { "+" } else { "" }),
            style(if burst { ACCENT_BOLD } else { FG }),
        );
        if let (Some(rejected), Some(target)) = (&round.rejected, target) {
            let (text, crossed) = self.rejected(&word(rejected));
            row.add(" · override: ", style(MUTED));
            row.add(text, crossed);
            row.add(" → ", style(MUTED));
            row.add(word(&target.text), style(STRONG));
        }
        row
    }

    fn speed_row(&self, turn: Option<&Turn>, w: usize) -> Runs {
        let style = |tone| self.ink.style(tone);
        let number = |value: Option<f64>| {
            value.map_or_else(|| "—".to_owned(), |value| format!("{value:.1}"))
        };
        let passes = turn.filter(|turn| turn.passes > 0);
        let per_pass = passes.map(|turn| turn.total() as f64 / turn.passes as f64);
        let live = turn.is_some_and(|turn| turn.ended.is_none());
        let power_mw = match turn {
            Some(turn) if !live => turn.power_mw,
            _ => self.server().and_then(|server| server.power_mw),
        };
        let watts = power_mw.filter(|&mw| mw > 0).map(|mw| f64::from(mw) / 1e3);
        // The GPU works for all lanes at once.
        let total = match self.server() {
            Some(server) if live => server
                .active
                .iter()
                .filter_map(Turn::tok_s)
                .reduce(|a, b| a + b),
            _ => turn.and_then(Turn::tok_s),
        };
        let per_joule = total.zip(watts).map(|(speed, watts)| speed / watts);
        let mut row = Runs::default().text("  ", style(FG));
        for (value, unit) in [
            (number(turn.and_then(Turn::tok_s)), " tok/s"),
            (number(per_pass), " tok/pass"),
            (
                watts.map_or_else(|| "—".into(), |watts| format!("{watts:.0}")),
                " W",
            ),
        ] {
            row.add(value, style(STRONG));
            row.add(unit, style(MUTED));
            row.add(if unit == " W" { " · " } else { " │ " }, style(RULE));
        }
        row.add(
            per_joule.map_or_else(|| "—".into(), |value| format!("{value:.2}")),
            style(STRONG),
        );
        row.add(" tok/J  ", style(MUTED));
        let cells = w.saturating_sub(row.width() + 2).min(48);
        if let Some(turn) = passes.filter(|_| cells >= 6) {
            for (source, cells) in SOURCES.into_iter().zip(shares(&turn.counts, cells)) {
                let glyph = match source {
                    _ if self.ink.color => "█",
                    TokenSource::Target => "░",
                    TokenSource::Lookup => "▓",
                    _ => "█",
                };
                row.add(glyph.repeat(cells), source_style(&self.ink, source));
            }
        }
        row
    }

    fn legend(&self, turn: Option<&Turn>) -> Runs {
        let mut row = Runs::default().text("  ", self.ink.style(FG));
        let Some(turn) = turn.filter(|turn| turn.total() > 0) else {
            return row.text("no tokens yet", self.ink.style(MUTED));
        };
        let percents = shares(&turn.counts, 100);
        let mut first = true;
        for ((source, count), percent) in SOURCES.into_iter().zip(turn.counts).zip(percents) {
            if count == 0 {
                continue;
            }
            if !std::mem::replace(&mut first, false) {
                row.add(" · ", self.ink.style(RULE));
            }
            row.add("● ", source_style(&self.ink, source));
            row.add(
                format!("{} {percent}%", source_name(source)),
                self.ink.style(FG),
            );
        }
        row.add(
            format!("   {} tok", group(turn.total())),
            self.ink.style(MUTED),
        );
        if let Some(reason) = &turn.ended {
            row.add(format!(" · {reason}"), self.ink.style(MUTED));
        }
        row
    }

    fn keys(&self) -> Runs {
        if let Some((notice, _)) = &self.notice {
            return Runs::default().text(format!("  {notice}"), self.ink.style(WARN));
        }
        let keys = match self.replay {
            Some(_) => "Space pause · -/+ speed · ←/→ step when paused · h thinking · t theme · Esc back · q quit",
            None => "r replay · ←/→ model · a auto · l lane · h thinking · t theme · q quit",
        };
        Runs::default().text(format!("  {keys}"), self.ink.style(MUTED))
    }
}

/// Splits `total` in proportion to `counts` so that the parts add up to it.
fn shares(counts: &[usize; SOURCES.len()], total: usize) -> [usize; SOURCES.len()] {
    let sum: usize = counts.iter().sum::<usize>().max(1);
    let mut parts = counts.map(|count| count * total / sum);
    let mut order: Vec<usize> = (0..counts.len()).filter(|&i| counts[i] > 0).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(counts[i] * total % sum));
    let left = total.saturating_sub(parts.iter().sum());
    order.into_iter().take(left).for_each(|i| parts[i] += 1);
    parts
}

fn draw(frame: &mut Frame<'_>, app: &mut App) {
    let area = frame.area();
    let lines = app.screen(usize::from(area.width), usize::from(area.height));
    frame.render_widget(Paragraph::new(lines).style(app.ink.style(FG)), area);
}

pub(crate) fn run(args: &[String]) -> Result<(), String> {
    let Some(Options {
        url,
        api_key,
        color,
    }) = parse_options(args)?
    else {
        return Ok(());
    };
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        return Err("bare xray requires an interactive terminal".into());
    }
    let (events, received) = mpsc::channel();
    connect(url, api_key, events)?;
    let mut app = App::new(Ink::new(theme::active(), color));
    let started = Instant::now();
    let _restore = RestoreTerminal;
    let mut terminal = ratatui::try_init().map_err(|error| error.to_string())?;
    let mut waiting = VecDeque::new();
    let mut redraw = true;
    loop {
        app.tick(started.elapsed());
        waiting.extend(received.try_iter());
        while let Some(net) = waiting.pop_front() {
            redraw = true;
            // Let a draft be seen before its verdict, unless the screen falls behind.
            if app.receive(net) && waiting.len() < PATIENCE {
                break;
            }
        }
        if redraw || app.animated() {
            terminal
                .draw(|frame| draw(frame, &mut app))
                .map_err(|error| error.to_string())?;
            redraw = false;
        }
        let next = Instant::now() + FRAME;
        while event::poll(next.saturating_duration_since(Instant::now()))
            .map_err(|error| error.to_string())?
        {
            redraw = true;
            let Event::Key(key) = event::read().map_err(|error| error.to_string())? else {
                continue;
            };
            if key.kind != KeyEventKind::Press {
                continue;
            }
            if key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL) {
                return Ok(());
            }
            match app.key(key.code) {
                Action::None => {}
                Action::Quit => return Ok(()),
                Action::SaveTheme => {
                    let name = app.ink.palette.name;
                    theme::set_active(name);
                    if let Err(error) = theme::save(name) {
                        app.say(format!("theme not saved: {error}"));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
