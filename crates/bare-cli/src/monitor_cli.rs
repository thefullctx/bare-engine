use std::collections::VecDeque;
use std::env;
use std::io::{self, IsTerminal};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use bare_server::monitor::{MonitorSnapshot, RecentRequest, RequestStatus, MONITOR_PATH};
use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use ratatui::text::Line;
use ratatui::widgets::Paragraph;
use ratatui::Frame;

use crate::chat_cli::{is_loopback_host, HttpConnection, DEFAULT_URL};
use crate::theme::{
    self, Ink, Row, ThemeName, Tone, ACCENT, ACCENT_BOLD, ERROR, FG, MUTED, RULE, STRONG, WARN,
};
use crate::parse_str_flag;

const HELP: &str = "\
USAGE
    bare monitor [--url <http://host:port>] [--api-key <key>] [--no-color]

Attach to a running bare server. Defaults to http://127.0.0.1:8080
and uses --api-key, else BARE_API_KEY when set. When attached to a
loopback address, bare monitor discovers other local bare servers on
ports 8080-8089. Press ←/→ (or m) to switch between served models,
1-9 to jump directly, and r to rescan. --no-color or NO_COLOR
draws without colour. Use ↑/↓ to browse recent requests and
Tab for extra columns in narrow terminals. SoloSpec counts refer to the
first visible request. Press t to switch between the
dark and light theme (saved for next time). Press q, Esc, or Ctrl+C to detach.";
const INTERVAL: Duration = Duration::from_secs(1);
const STALE_AFTER: Duration = Duration::from_secs(3);
pub(crate) const PROBE_TIMEOUT: Duration = Duration::from_millis(150);
const DISCOVER_INTERVAL: Duration = Duration::from_secs(10);
const PORT_RANGE: std::ops::RangeInclusive<u16> = 8080..=8089;
const HISTORY: usize = 60;
const MARGIN: usize = 3;
const NOTICE_FOR: Duration = Duration::from_secs(4);
const GIB: f64 = (1_u64 << 30) as f64;

#[derive(Debug, PartialEq)]
struct Options {
    url: String,
    explicit_url: bool,
    api_key: Option<String>,
    color: bool,
}

/// `None` means --help was printed.
fn parse_options(args: &[String]) -> Result<Option<Options>, String> {
    let mut options = Options {
        url: DEFAULT_URL.to_owned(),
        explicit_url: false,
        api_key: None,
        color: true,
    };
    let mut i = 0;
    while let Some(flag) = args.get(i) {
        match flag.as_str() {
            "--url" => {
                options.url = parse_str_flag(args, &mut i, flag)?;
                options.explicit_url = true;
            }
            "--api-key" => options.api_key = Some(parse_str_flag(args, &mut i, flag)?),
            "--no-color" => options.color = false,
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(None);
            }
            _ => return Err(format!("unexpected argument for `bare monitor`: {flag}")),
        }
        i += 1;
    }
    options.api_key = options.api_key.or_else(|| env::var("BARE_API_KEY").ok());
    options.color &= env::var_os("NO_COLOR").is_none();
    Ok(Some(options))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MonitorTarget {
    pub(crate) url: String,
    pub(crate) authority: String,
    pub(crate) port: u16,
    pub(crate) model: Option<String>,
}

impl MonitorTarget {
    fn from_connection(connection: &HttpConnection, model: Option<String>) -> Self {
        Self {
            url: connection.endpoint_url(),
            authority: connection.authority().to_owned(),
            port: connection.port(),
            model,
        }
    }

    pub(crate) fn label(&self) -> String {
        self.model
            .as_deref()
            .filter(|m| !m.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| self.authority.clone())
    }
}

enum PollCmd {
    Switch { url: String, generation: u64 },
    Rescan { current_url: String },
}

enum PollEvent {
    Snapshot {
        generation: u64,
        result: Result<MonitorSnapshot, String>,
    },
    Targets(Vec<MonitorTarget>, bool),
}

fn discovery_urls(current: &HttpConnection) -> Vec<String> {
    let current_url = current.endpoint_url();
    if !is_loopback_host(current.host()) {
        return vec![current_url];
    }
    let current_port = current.port();
    let mut entries: Vec<(u16, String)> = PORT_RANGE
        .filter(|&port| port != current_port)
        .map(|port| (port, format!("http://127.0.0.1:{port}")))
        .collect();
    entries.push((current_port, current_url));
    entries.sort_by_key(|(port, _)| *port);
    entries.into_iter().map(|(_, url)| url).collect()
}

fn probe_targets_parallel(
    urls: &[String],
    api_key: Option<&str>,
    timeout: Duration,
) -> Vec<(MonitorTarget, MonitorSnapshot)> {
    std::thread::scope(|scope| {
        let probes: Vec<_> = urls
            .iter()
            .map(|url| {
                scope.spawn(move || {
                    let conn =
                        HttpConnection::new(url, api_key.map(str::to_owned), timeout, timeout)
                            .ok()?;
                    let snapshot = fetch_snapshot(&conn).ok()?;
                    let model = Some(short_name(&clean_label(&snapshot.model)));
                    Some((MonitorTarget::from_connection(&conn, model), snapshot))
                })
            })
            .collect();
        probes
            .into_iter()
            .filter_map(|probe| probe.join().ok().flatten())
            .collect()
    })
}

fn discover_targets(
    current: &HttpConnection,
    api_key: Option<&str>,
    timeout: Duration,
) -> Vec<(MonitorTarget, MonitorSnapshot)> {
    let urls = discovery_urls(current);
    probe_targets_parallel(&urls, api_key, timeout)
}

/// Probes loopback ports `8080..=8089` in parallel for running BARE servers
/// (verified via `GET /telemetry/v1`), returned in ascending port order.
pub(crate) fn discover_local_servers(
    api_key: Option<&str>,
    timeout: Duration,
) -> Vec<MonitorTarget> {
    let urls: Vec<String> = PORT_RANGE
        .map(|port| format!("http://127.0.0.1:{port}"))
        .collect();
    probe_targets_parallel(&urls, api_key, timeout)
        .into_iter()
        .map(|(target, _)| target)
        .collect()
}

pub(crate) fn run(args: &[String]) -> Result<(), String> {
    let Some(Options {
        url,
        explicit_url,
        api_key,
        color,
    }) = parse_options(args)?
    else {
        return Ok(());
    };
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        return Err("bare monitor requires an interactive terminal".into());
    }

    let timeout = Duration::from_secs(2);
    let initial_conn = HttpConnection::new(&url, api_key.clone(), timeout, timeout)?;
    let initial_url = initial_conn.endpoint_url();
    let initial_loopback = is_loopback_host(initial_conn.host());
    let discovered = discover_targets(&initial_conn, api_key.as_deref(), PROBE_TIMEOUT);

    let has_initial = discovered.iter().any(|(t, _)| t.url == initial_url);
    let pick_url = if !explicit_url && !has_initial {
        discovered
            .first()
            .map(|(t, _)| t.url.clone())
            .unwrap_or_else(|| initial_url.clone())
    } else {
        initial_url.clone()
    };
    let active_conn = if pick_url == initial_url {
        initial_conn
    } else {
        HttpConnection::new(&pick_url, api_key.clone(), timeout, timeout)?
    };
    let mut initial_targets = Vec::with_capacity(discovered.len());
    let mut initial_snapshot = None;
    for (target, snapshot) in discovered {
        if target.url == pick_url {
            initial_snapshot = Some(snapshot);
        }
        initial_targets.push(target);
    }
    let active_url = pick_url;
    let fallback_target = MonitorTarget::from_connection(&active_conn, None);
    let mut dashboard = Dashboard {
        ink: Ink::new(theme::active(), color),
        targets: vec![fallback_target],
        ..Dashboard::default()
    };
    dashboard.merge_targets(initial_targets, false);
    if let Some(snapshot) = initial_snapshot {
        dashboard.update(Ok(snapshot));
    }

    let (events, received) = mpsc::sync_channel(16);
    let (cmd_tx, cmd_rx) = mpsc::channel::<PollCmd>();
    let mut generation = 0u64;
    let poll_api_key = api_key.clone();
    std::thread::Builder::new()
        .name("bare-monitor-poll".into())
        .spawn(move || {
            let mut conn = active_conn;
            let mut gen = generation;
            let mut last_scan = Instant::now();
            let mut skip_poll = false;
            loop {
                let started = Instant::now();
                if !skip_poll {
                    let result = fetch_snapshot(&conn);
                    if matches!(
                        events.try_send(PollEvent::Snapshot {
                            generation: gen,
                            result,
                        }),
                        Err(mpsc::TrySendError::Disconnected(_))
                    ) {
                        break;
                    }
                    if is_loopback_host(conn.host()) && last_scan.elapsed() >= DISCOVER_INTERVAL {
                        let found: Vec<MonitorTarget> =
                            discover_targets(&conn, poll_api_key.as_deref(), PROBE_TIMEOUT)
                                .into_iter()
                                .map(|(t, _)| t)
                                .collect();
                        last_scan = Instant::now();
                        if matches!(
                            events.try_send(PollEvent::Targets(found, false)),
                            Err(mpsc::TrySendError::Disconnected(_))
                        ) {
                            break;
                        }
                    }
                }
                skip_poll = false;
                match cmd_rx.recv_timeout(INTERVAL.saturating_sub(started.elapsed())) {
                    Ok(PollCmd::Switch {
                        url: next_url,
                        generation: next_gen,
                    }) => {
                        gen = next_gen;
                        match HttpConnection::new(&next_url, poll_api_key.clone(), timeout, timeout)
                        {
                            Ok(next_conn) => conn = next_conn,
                            Err(error) => {
                                let _ = events.try_send(PollEvent::Snapshot {
                                    generation: gen,
                                    result: Err(error),
                                });
                                skip_poll = true;
                            }
                        }
                    }
                    Ok(PollCmd::Rescan { current_url }) => {
                        let probe_conn = HttpConnection::new(
                            &current_url,
                            poll_api_key.clone(),
                            PROBE_TIMEOUT,
                            PROBE_TIMEOUT,
                        );
                        let found = probe_conn
                            .ok()
                            .map(|c| {
                                discover_targets(&c, poll_api_key.as_deref(), PROBE_TIMEOUT)
                                    .into_iter()
                                    .map(|(t, _)| t)
                                    .collect()
                            })
                            .unwrap_or_default();
                        last_scan = Instant::now();
                        if matches!(
                            events.try_send(PollEvent::Targets(found, true)),
                            Err(mpsc::TrySendError::Disconnected(_))
                        ) {
                            break;
                        }
                        skip_poll = true;
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
        })
        .map_err(|error| error.to_string())?;

    let _restore = RestoreTerminal;
    let mut terminal = ratatui::try_init().map_err(|error| error.to_string())?;
    let mut current_url = active_url;
    let mut redraw = true;
    loop {
        while let Ok(ev) = received.try_recv() {
            match ev {
                PollEvent::Snapshot {
                    generation: ev_gen,
                    result,
                } => {
                    if ev_gen == generation {
                        dashboard.update(result);
                        redraw = true;
                    }
                }
                PollEvent::Targets(found, manual) => {
                    dashboard.merge_targets(found, manual);
                    redraw = true;
                }
            }
        }
        redraw |= dashboard.expire();
        if redraw {
            terminal
                .draw(|frame| draw(frame, &dashboard, &current_url))
                .map_err(|error| error.to_string())?;
        }
        redraw = false;
        if event::poll(Duration::from_millis(100)).map_err(|error| error.to_string())? {
            match event::read().map_err(|error| error.to_string())? {
                Event::Key(key) if key.kind == KeyEventKind::Press => {
                    if matches!(key.code, KeyCode::Char('q') | KeyCode::Esc)
                        || (key.code == KeyCode::Char('c')
                            && key.modifiers.contains(KeyModifiers::CONTROL))
                    {
                        return Ok(());
                    }
                    let switched = match key.code {
                        KeyCode::Char('m') | KeyCode::Right | KeyCode::Char(']') => {
                            if let Some(next_url) = dashboard.switch_delta(1) {
                                Some(next_url)
                            } else {
                                if initial_loopback {
                                    dashboard.set_notice("scanning 8080–8089…");
                                    let _ = cmd_tx.send(PollCmd::Rescan {
                                        current_url: current_url.clone(),
                                    });
                                } else {
                                    dashboard.set_notice("single server (--url)");
                                }
                                redraw = true;
                                None
                            }
                        }
                        KeyCode::Left | KeyCode::Char('[') => {
                            if let Some(next_url) = dashboard.switch_delta(-1) {
                                Some(next_url)
                            } else {
                                if initial_loopback {
                                    dashboard.set_notice("scanning 8080–8089…");
                                    let _ = cmd_tx.send(PollCmd::Rescan {
                                        current_url: current_url.clone(),
                                    });
                                } else {
                                    dashboard.set_notice("single server (--url)");
                                }
                                redraw = true;
                                None
                            }
                        }
                        KeyCode::Char(c @ '1'..='9') => {
                            let idx = (c as u8 - b'1') as usize;
                            dashboard.switch_to(idx)
                        }
                        KeyCode::Char('r') => {
                            if initial_loopback {
                                dashboard.set_notice("scanning 8080–8089…");
                                let _ = cmd_tx.send(PollCmd::Rescan {
                                    current_url: current_url.clone(),
                                });
                            } else {
                                dashboard.set_notice("rescan requires a loopback server");
                            }
                            redraw = true;
                            None
                        }
                        other => {
                            redraw = dashboard.handle_key(other);
                            None
                        }
                    };
                    if let Some(next_url) = switched {
                        current_url = next_url;
                        generation += 1;
                        let _ = cmd_tx.send(PollCmd::Switch {
                            url: current_url.clone(),
                            generation,
                        });
                        redraw = true;
                    }
                }
                Event::Resize(..) => redraw = true,
                _ => {}
            }
        }
    }
}

fn fetch_snapshot(connection: &HttpConnection) -> Result<MonitorSnapshot, String> {
    let json = connection.get_json(MONITOR_PATH)?;
    serde_json::from_value(json).map_err(|error| format!("invalid telemetry: {error}"))
}

pub(crate) struct RestoreTerminal;

impl Drop for RestoreTerminal {
    fn drop(&mut self) {
        let _ = ratatui::try_restore();
    }
}

pub(super) struct Dashboard {
    snapshot: Option<MonitorSnapshot>,
    history: VecDeque<Sample>,
    last_good: Option<Instant>,
    error: Option<String>,
    recent_offset: usize,
    more_columns: bool,
    pub(super) ink: Ink,
    embedded: bool,
    /// A short message in the footer (theme saved), and when it appeared.
    notice: Option<(String, Instant)>,
    targets: Vec<MonitorTarget>,
    active_target: usize,
}

impl Default for Dashboard {
    fn default() -> Self {
        Self {
            snapshot: None,
            history: VecDeque::new(),
            last_good: None,
            error: None,
            recent_offset: 0,
            more_columns: false,
            ink: Ink::new(ThemeName::Dark, true).truecolor(),
            embedded: false,
            notice: None,
            targets: Vec::new(),
            active_target: 0,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Sample {
    at_ms: u64,
    output: Option<f64>,
    prefill: Option<f64>,
    memory: Option<f64>,
    power_watts: Option<f64>,
}

impl Dashboard {
    pub(super) fn embedded(ink: Ink) -> Self {
        Self { ink, embedded: true, ..Self::default() }
    }

    pub(super) fn handle_key(&mut self, code: KeyCode) -> bool {
        match code {
            KeyCode::Up => self.scroll_recent(-1),
            KeyCode::Down => self.scroll_recent(1),
            KeyCode::Tab => {
                self.more_columns = !self.more_columns;
                true
            }
            KeyCode::Char('t') => {
                self.toggle_theme();
                true
            }
            _ => false,
        }
    }

    pub(super) fn update(&mut self, snapshot: Result<MonitorSnapshot, String>) {
        let snapshot = match snapshot {
            Ok(snapshot) => snapshot,
            Err(error) => {
                self.error = Some(clean_label(&error));
                return;
            }
        };
        let previous = self.snapshot.as_ref().filter(|previous| {
            self.error.is_none()
                && previous.instance_id == snapshot.instance_id
                && (1..=STALE_AFTER.as_millis() as u64)
                    .contains(&snapshot.sample_ms.saturating_sub(previous.sample_ms))
        });
        if previous.is_none() {
            self.history.clear();
        }
        if self
            .snapshot
            .as_ref()
            .is_some_and(|s| s.instance_id != snapshot.instance_id)
        {
            self.recent_offset = 0;
        }
        self.recent_offset = self
            .recent_offset
            .min(snapshot.recent_requests.len().saturating_sub(1));
        let mut sample = Sample {
            at_ms: snapshot.sample_ms,
            memory: memory_used(&snapshot).map(|(used, total)| used as f64 / total as f64),
            power_watts: snapshot.gpu_power_mw.map(|mw| f64::from(mw) / 1000.0),
            ..Default::default()
        };
        if let Some(previous) = previous {
            let seconds = (snapshot.sample_ms - previous.sample_ms) as f64 / 1000.0;
            sample.output = snapshot
                .output_tokens_total
                .checked_sub(previous.output_tokens_total)
                .map(|tokens| tokens as f64 / seconds);
            sample.prefill = snapshot
                .prefill_tokens_total
                .and_then(|total| total.checked_sub(previous.prefill_tokens_total.unwrap_or(0)))
                .filter(|&tokens| tokens > 0)
                .map(|tokens| tokens as f64 / seconds);
        } else if snapshot.active_requests == 0 {
            sample.output = Some(0.0);
        }
        while self.history.front().is_some_and(|old| {
            self.history.len() >= HISTORY || sample.at_ms.saturating_sub(old.at_ms) > 60_000
        }) {
            self.history.pop_front();
        }
        self.history.push_back(sample);
        self.snapshot = Some(snapshot);
        if let Some(target) = self.targets.get_mut(self.active_target) {
            if let Some(model) = self.snapshot.as_ref().map(|s| short_name(&clean_label(&s.model))) {
                target.model = Some(model);
            }
        }
        self.last_good = Some(Instant::now());
        self.error = None;
    }

    fn set_notice(&mut self, message: impl Into<String>) {
        self.notice = Some((message.into(), Instant::now()));
    }

    fn merge_targets(&mut self, discovered: Vec<MonitorTarget>, manual: bool) {
        let active = self.targets.get(self.active_target).cloned();
        let mut merged = discovered;
        if let Some(current) = active {
            if !merged.iter().any(|t| t.url == current.url) {
                let pos = merged
                    .iter()
                    .position(|t| t.port > current.port)
                    .unwrap_or(merged.len());
                merged.insert(pos, current.clone());
            }
            self.active_target = merged
                .iter()
                .position(|t| t.url == current.url)
                .unwrap_or(0);
        } else {
            self.active_target = 0;
        }
        self.targets = merged;
        if manual {
            let n = self.targets.len();
            let msg = if n <= 1 {
                "only 1 bare server found on 8080–8089".to_owned()
            } else {
                format!("found {n} bare servers")
            };
            self.set_notice(msg);
        }
    }

    fn reset_for_switch(&mut self) -> String {
        self.snapshot = None;
        self.history.clear();
        self.last_good = None;
        self.error = None;
        self.recent_offset = 0;
        let target = &self.targets[self.active_target];
        let msg = format!(
            "switched to {} (:{} ) · {}/{}",
            target.label(),
            target.port,
            self.active_target + 1,
            self.targets.len()
        )
        .replace(" )", ")");
        let url = target.url.clone();
        self.set_notice(msg);
        url
    }

    fn switch_delta(&mut self, delta: isize) -> Option<String> {
        let n = self.targets.len();
        if n <= 1 {
            return None;
        }
        let next = (self.active_target as isize + delta).rem_euclid(n as isize) as usize;
        if next == self.active_target {
            return None;
        }
        self.active_target = next;
        Some(self.reset_for_switch())
    }

    fn switch_to(&mut self, idx: usize) -> Option<String> {
        if idx >= self.targets.len() || idx == self.active_target {
            return None;
        }
        self.active_target = idx;
        Some(self.reset_for_switch())
    }

    fn toggle_theme(&mut self) {
        let next = self.ink.palette.name.toggled();
        self.ink = Ink { palette: next.palette(), ..self.ink };
        theme::set_active(next);
        let message = match theme::save(next) {
            Ok(path) => format!("{} theme · saved to {}", next.as_str(), theme::tilde(&path)),
            Err(error) => format!("{} theme · not saved: {error}", next.as_str()),
        };
        self.notice = Some((message, Instant::now()));
    }

    pub(super) fn expire(&mut self) -> bool {
        if self.notice.as_ref().is_some_and(|(_, at)| at.elapsed() > NOTICE_FOR) {
            self.notice = None;
            return true;
        }
        if self.error.is_none() && self.last_good.is_some_and(|at| at.elapsed() > STALE_AFTER) {
            self.error = Some("waiting for a fresh sample".into());
            return true;
        }
        false
    }

    fn scroll_recent(&mut self, step: isize) -> bool {
        let last = self
            .snapshot
            .as_ref()
            .map_or(0, |s| s.recent_requests.len().saturating_sub(1));
        let offset = self.recent_offset.saturating_add_signed(step).min(last);
        let changed = offset != self.recent_offset;
        self.recent_offset = offset;
        changed
    }
}

pub(crate) fn clean_label(text: &str) -> String {
    text.chars().filter(|ch| !ch.is_control()).collect()
}

fn memory_used(snapshot: &MonitorSnapshot) -> Option<(u64, u64)> {
    let memory = snapshot
        .memory
        .as_ref()
        .filter(|memory| memory.total_bytes > 0)?;
    Some((
        memory.total_bytes.checked_sub(memory.available_bytes)?,
        memory.total_bytes,
    ))
}

fn state(snapshot: Option<&MonitorSnapshot>, sample: Sample) -> (&'static str, Tone) {
    match snapshot {
        Some(s) if s.active_requests > 0 && sample.output.is_some_and(|v| v > 0.0) => {
            ("GENERATING", ACCENT)
        }
        Some(s) if s.active_requests > 0 && sample.prefill.is_some() => ("READING PROMPT", ACCENT),
        Some(s) if s.active_requests > 0 => ("WORKING", ACCENT),
        Some(s) if s.queued_requests > 0 => ("QUEUED", WARN),
        Some(_) => ("IDLE", ACCENT),
        None => ("CONNECTING", MUTED),
    }
}

pub(crate) fn short_name(path: &str) -> String {
    let trimmed = path.trim_end_matches('/');
    trimmed
        .rsplit('/')
        .next()
        .filter(|name| !name.is_empty())
        .unwrap_or(trimmed)
        .to_owned()
}

fn draw(frame: &mut Frame<'_>, dashboard: &Dashboard, url: &str) {
    let area = frame.area();
    let ink = &dashboard.ink;
    let lines: Vec<Line<'static>> = screen(
        dashboard,
        url,
        usize::from(area.width),
        usize::from(area.height),
    )
    .iter()
    .map(|row| row.to_line(ink))
    .collect();
    frame.render_widget(Paragraph::new(lines).style(ink.style(FG)), area);
}

/// How the four tiles are laid out.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Layout {
    /// Four across, as in the mockup.
    Wide,
    /// Two by two.
    Grid,
    /// One line per tile.
    Compact,
}

/// The whole screen as rows, top to bottom.
pub(super) fn screen(dashboard: &Dashboard, url: &str, width: usize, height: usize) -> Vec<Row> {
    if width < 28 || height < 12 {
        let hint = if dashboard.embedded { "m serve" } else { "q detach" };
        return vec![Row::new().text(format!("Terminal too small · {hint}"), MUTED)];
    }
    let end = width - MARGIN;
    let layout = if width < 66 || height < 20 {
        Layout::Compact
    } else if width < 92 {
        Layout::Grid
    } else {
        Layout::Wide
    };
    let snapshot = dashboard
        .snapshot
        .as_ref()
        .filter(|_| dashboard.error.is_none());
    let sample = snapshot
        .and(dashboard.history.back().copied())
        .unwrap_or_default();
    let mut rows = Vec::new();
    if layout != Layout::Compact {
        rows.push(Row::new());
    }

    // BARE / MONITOR   model                                  ● IDLE
    let (status, tone) = match &dashboard.error {
        Some(_) if dashboard.snapshot.is_some() => ("STALE", WARN),
        Some(_) => ("DISCONNECTED", WARN),
        None => state(snapshot, sample),
    };
    let model_path = dashboard
        .snapshot
        .as_ref()
        .map_or_else(|| clean_label(url), |s| clean_label(&s.model));
    let status = Row::new().text(format!("● {status}"), tone.bold());
    let mut title = Row::new()
        .gap(MARGIN)
        .text("BARE", ACCENT_BOLD)
        .text(" / MONITOR", MUTED.bold());
    let model_col = MARGIN + 18;
    let room = end.saturating_sub(model_col + status.width() + 2);
    if room >= 8 {
        let badge = (!dashboard.embedded && dashboard.targets.len() > 1)
            .then(|| {
                let port = dashboard
                    .targets
                    .get(dashboard.active_target)
                    .map_or(0, |t| t.port);
                format!(
                    " [{}/{} · :{}]",
                    dashboard.active_target + 1,
                    dashboard.targets.len(),
                    port
                )
            });
        let badge_w = badge.as_deref().map_or(0, theme::width);
        let name = short_name(&model_path);
        if let Some(badge) = badge.filter(|_| badge_w + 4 <= room) {
            title = title
                .at(model_col)
                .text(theme::clip(&name, room - badge_w), STRONG)
                .text(badge, MUTED);
        } else {
            title = title.at(model_col).text(theme::clip(&name, room), STRONG);
        }
    }
    rows.push(title.right(status, end));
    rows.push(rule(MARGIN, end));

    // path or error                              0 active · 0 queued
    let dot = if layout == Layout::Compact { " · " } else { "   ·   " };
    let activity = snapshot.map_or_else(Row::new, |s| {
        Row::new()
            .text(format!("{} active", s.active_requests), MUTED)
            .text(dot, MUTED)
            .text(
                format!("{} queued", s.queued_requests),
                if s.queued_requests > 0 { WARN } else { MUTED },
            )
    });
    let (left, left_tone) = match &dashboard.error {
        Some(error) => (error.clone(), WARN),
        None => (model_path, MUTED),
    };
    let room = end.saturating_sub(MARGIN + activity.width() + 3);
    rows.push(
        Row::new()
            .gap(MARGIN)
            .text(theme::clip(&left, room), left_tone)
            .right(activity, end),
    );

    let history = snapshot.map(|_| &dashboard.history);
    let tiles = tiles(history, snapshot, sample);
    match layout {
        Layout::Wide => {
            rows.push(Row::new());
            let span = end - MARGIN;
            let starts: Vec<usize> = [0, 26, 53, 82]
                .iter()
                .map(|f| MARGIN + span * f / 106)
                .collect();
            rows.extend(tile_rows(&tiles, &starts, end, true));
            rows.push(Row::new());
        }
        Layout::Grid => {
            rows.push(Row::new());
            let starts = [MARGIN, MARGIN + (end - MARGIN) / 2 + 2];
            rows.extend(tile_rows(&tiles[..2], &starts, end, false));
            rows.push(Row::new());
            rows.extend(tile_rows(&tiles[2..], &starts, end, false));
            rows.push(Row::new());
        }
        Layout::Compact => {
            for tile in &tiles {
                let value_col = MARGIN + 9;
                let graph_col = value_col + 18;
                let mut row = Row::new()
                    .gap(MARGIN)
                    .text(tile.short, MUTED)
                    .at(value_col)
                    .text(tile.value.clone(), STRONG);
                if end >= graph_col + 4 {
                    row = row.at(graph_col).append((tile.graph)(end - graph_col));
                }
                rows.push(row);
            }
        }
    }

    // Recent requests fill the rest, above the footer.
    let all = dashboard
        .snapshot
        .as_ref()
        .map_or(&[][..], |s| s.recent_requests.as_slice());
    let table = columns(width, dashboard.more_columns);
    if let Some(s) = snapshot.filter(|s| s.solospec_loaded) {
        let label = s.recent_requests.get(dashboard.recent_offset)
            .and_then(|r| r.solospec)
            .map_or_else(|| "SoloSpec loaded".into(), |counts| {
                format!("{} · top row", crate::qwen35_cli::solospec_label(counts))
            });
        rows.push(Row::new().gap(MARGIN).text(theme::clip(&label, end - MARGIN), ACCENT));
    }
    let spaced = layout == Layout::Wide && height >= 26;
    let fixed = rows.len() + 2 + usize::from(spaced) + usize::from(layout != Layout::Compact) + 1;
    let capacity = height.saturating_sub(fixed).max(1);
    let start = dashboard.recent_offset;
    let stop = (start + capacity).min(all.len());
    let mut detail = if all.is_empty() {
        "UTC".to_owned()
    } else if start == 0 && stop == all.len() {
        format!("{} most recent  ·  UTC", all.len())
    } else {
        format!("{}–{stop} of {}  ·  UTC", start + 1, all.len())
    };
    if dashboard.error.is_some() && dashboard.snapshot.is_some() {
        detail = format!("last seen  ·  {detail}");
    }
    rows.push(theme::strip("RECENT REQUESTS", &detail, MARGIN, end));
    if spaced {
        rows.push(Row::new());
    }
    rows.push(table_row(&table, |c| Row::new().text(c.title, MUTED)));
    if layout != Layout::Compact {
        rows.push(rule(MARGIN, end));
    }
    if all.is_empty() {
        rows.push(Row::new().gap(MARGIN + 1).text("—", MUTED));
    }
    let fastest = all
        .iter()
        .filter_map(|r| r.decode_tok_s)
        .fold(0.0_f64, f64::max);
    let compact_counts = width < 66;
    for request in &all[start..stop] {
        let (cells, status_tone) = request_cells(request, compact_counts);
        rows.push(table_row(&table, |c| {
            let text = |i: usize, tone: Tone| Row::new().text(theme::clip(&cells[i], c.width), tone);
            match c.kind {
                Col::Time => text(0, MUTED),
                Col::Status => text(1, status_tone),
                Col::TokS => text(5, ACCENT),
                Col::Bar => {
                    let width = c.width - 2;
                    let fraction = request
                        .decode_tok_s
                        .filter(|_| fastest > 0.0)
                        .map_or(0.0, |v| v / (fastest * 1.05));
                    let filled = (fraction * width as f64).floor() / width as f64;
                    Row::new().gap(2).append(theme::meter(filled, width))
                }
                kind => text(kind as usize, FG),
            }
        }));
    }
    while rows.len() + 1 < height {
        rows.push(Row::new());
    }

    // Footer keys, and a notice (theme saved) on the right.
    let narrow = width < 66;
    let space = if narrow { "  " } else { "   " };
    let key = |row: Row, k: &str, label: &str| row.text(k, ACCENT).text(format!(" {label}{space}"), MUTED);
    let mut footer = Row::new().gap(MARGIN);
    if dashboard.embedded {
        footer = key(footer, "m", "serve");
    } else {
        footer = key(footer, if narrow { "m" } else { "←→/m" }, "model");
    }
    footer = key(footer, "↑↓", if narrow { "rows" } else { "scroll" });
    if narrow {
        footer = key(footer, "Tab", "cols");
    }
    footer = key(footer, "t", "theme");
    if !dashboard.embedded {
        footer = key(footer, "q", "detach");
    } else if !narrow {
        footer = key(footer, "ctrl+c", "stop");
    }
    if let Some((notice, _)) = &dashboard.notice {
        let room = end.saturating_sub(footer.width() + 1);
        footer = footer.right(Row::new().text(theme::clip(notice, room), MUTED), end);
    }
    rows.push(footer);
    rows
}

fn rule(from: usize, end: usize) -> Row {
    Row::new().gap(from).text("─".repeat(end.saturating_sub(from)), RULE)
}

struct Tile<'a> {
    label: &'static str,
    short: &'static str,
    value: String,
    graph: Box<dyn Fn(usize) -> Row + 'a>,
    caption: Box<dyn Fn(usize) -> String + 'a>,
}

fn tiles<'a>(
    history: Option<&'a VecDeque<Sample>>,
    snapshot: Option<&MonitorSnapshot>,
    sample: Sample,
) -> [Tile<'a>; 4] {
    let rate = |value: Option<f64>| value.map_or("—".into(), |v| format!("{v:.1} tok/s"));
    let memory = snapshot.and_then(memory_used);
    // Keep idle power below full scale even before the first busy sample.
    // Extend the chart range for higher readings; this is not a GPU power limit.
    let peak_watts = history
        .into_iter()
        .flatten()
        .filter_map(|s| s.power_watts)
        .fold(50.0, f64::max);
    let scale_watts = (peak_watts / 10.0).ceil() * 10.0;
    [
        Tile {
            label: "LIVE OUTPUT",
            short: "OUTPUT",
            value: rate(sample.output),
            graph: Box::new(move |w| trend(history, |s| s.output, w, None, "━")),
            caption: Box::new(move |w| {
                history
                    .and_then(|h| visible_samples(h, w).next())
                    .filter(|first| first.at_ms < sample.at_ms)
                    .map_or_else(
                        || "Aggregate".to_owned(),
                        |first| {
                            let secs = (sample.at_ms - first.at_ms) as f64 / 1000.0;
                            format!("Aggregate · {secs:.0}s")
                        },
                    )
            }),
        },
        Tile {
            label: "PROMPT PROCESSING",
            short: "PREFILL",
            value: rate(sample.prefill),
            graph: Box::new(move |w| trend(history, |s| s.prefill, w, None, "·")),
            caption: Box::new(|_| "New prompt tokens".to_owned()),
        },
        Tile {
            label: "UNIFIED MEMORY",
            short: "MEMORY",
            value: memory.map_or("—".into(), |(used, total)| {
                format!("{:.1} / {:.1} GiB", used as f64 / GIB, total as f64 / GIB)
            }),
            graph: Box::new(move |w| match sample.memory {
                Some(fraction) if w >= 9 => theme::meter(fraction, w - 5)
                    .text(format!("{:>5}", format!("{:.0}%", fraction * 100.0)), ACCENT),
                _ => Row::new().text("·".repeat(w), RULE),
            }),
            caption: Box::new(move |_| {
                memory.map_or(String::new(), |(used, total)| {
                    format!("{:.1} GiB free", (total - used) as f64 / GIB)
                })
            }),
        },
        Tile {
            label: "GPU POWER",
            short: "POWER",
            value: sample
                .power_watts
                .map_or("—".into(), |watts| format!("{watts:.1} W")),
            graph: Box::new(move |w| trend(history, |s| s.power_watts, w, Some(scale_watts), "·")),
            caption: Box::new(move |_| format!("History · 0–{scale_watts:.0} W")),
        },
    ]
}

/// Label, value, (blank,) graph and caption rows for tiles starting at `starts`.
fn tile_rows(tiles: &[Tile<'_>], starts: &[usize], end: usize, spaced: bool) -> Vec<Row> {
    let widths: Vec<usize> = (0..tiles.len())
        .map(|i| match starts.get(i + 1) {
            Some(next) => next - starts[i] - 5,
            None => end - starts[i],
        })
        .collect();
    let line = |cell: &dyn Fn(usize, usize) -> Row| {
        let mut row = Row::new();
        for (i, &start) in starts.iter().enumerate().take(tiles.len()) {
            row = row.at(start).append(cell(i, widths[i]));
        }
        row
    };
    let mut rows = vec![
        line(&|i, w| Row::new().text(theme::clip(tiles[i].label, w), MUTED)),
        line(&|i, w| Row::new().text(theme::clip(&tiles[i].value, w), STRONG)),
    ];
    if spaced {
        rows.push(Row::new());
    }
    rows.push(line(&|i, w| (tiles[i].graph)(w)));
    rows.push(line(&|i, w| Row::new().text(theme::clip(&(tiles[i].caption)(w), w), MUTED)));
    rows
}

fn visible_samples(history: &VecDeque<Sample>, width: usize) -> impl Iterator<Item = &Sample> + Clone {
    history.iter().skip(history.len().saturating_sub(width))
}

/// A `width`-cell history, newest on the right: accent blocks for values,
/// `zero` for idle samples and `·` before the history starts or for gaps.
fn trend(
    history: Option<&VecDeque<Sample>>,
    field: impl Fn(&Sample) -> Option<f64>,
    width: usize,
    max: Option<f64>,
    zero: &str,
) -> Row {
    let values: Vec<Option<f64>> = history
        .map(|h| visible_samples(h, width).map(&field).collect())
        .unwrap_or_default();
    let max = max.unwrap_or_else(|| values.iter().flatten().copied().fold(1.0, f64::max));
    let ramp = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    let mut row = Row::new().text("·".repeat(width - values.len()), RULE);
    for value in values {
        row = match value {
            None => row.text("·", RULE),
            Some(v) if v <= 0.0 => row.text(zero, RULE),
            Some(v) => {
                let step = ((v / max * 8.0).ceil() as usize).clamp(1, 8);
                row.text(ramp[step - 1].to_string(), ACCENT)
            }
        };
    }
    row
}

/// Request table columns, in `request_cells` order.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Col {
    Time = 0,
    Status = 1,
    Prompt = 2,
    Reused = 3,
    Output = 4,
    TokS = 5,
    Ttft = 6,
    Total = 7,
    Bar = 8,
}

struct Column {
    kind: Col,
    title: &'static str,
    start: usize,
    width: usize,
    right: bool,
}

fn columns(width: usize, more: bool) -> Vec<Column> {
    let left = MARGIN + 1;
    let span = width.saturating_sub(2 * left);
    let spec: Vec<(Col, &str, usize, bool)> = if width >= 92 {
        let bar = width.saturating_sub(96);
        let bar = if bar >= 6 { bar.min(40) } else { 0 };
        let mut spec = vec![
            (Col::Time, "Time", 13, false),
            (Col::Status, "Status", 9, false),
            (Col::Prompt, "Prompt", 7, true),
            (Col::Reused, "Reused", 11, true),
            (Col::Output, "Output", 11, true),
            (Col::TokS, "Tok/s", 12, true),
        ];
        if bar > 0 {
            spec.push((Col::Bar, "", bar + 2, false));
        }
        spec.extend([(Col::Ttft, "TTFT", 11, true), (Col::Total, "Total", 12, true)]);
        spec
    } else if width >= 66 {
        let n = span.saturating_sub(19) / 6;
        let full = n >= 8;
        vec![
            (Col::Time, "Time", 10, false),
            (Col::Status, "Status", 9, false),
            (Col::Prompt, if full { "Prompt" } else { "In" }, n, true),
            (Col::Reused, if full { "Reused" } else { "Reuse" }, n, true),
            (Col::Output, if full { "Output" } else { "Out" }, n, true),
            (Col::TokS, "Tok/s", n, true),
            (Col::Ttft, "TTFT", n, true),
            (Col::Total, "Total", n, true),
        ]
    } else if more {
        let n = (span.saturating_sub(9) / 3).max(5);
        vec![
            (Col::Time, "Time", 9, false),
            (Col::Reused, "Reuse", n, true),
            (Col::Ttft, "TTFT", n, true),
            (Col::Total, "Total", n, true),
        ]
    } else if width >= 52 {
        let n = span.saturating_sub(7) / 6;
        vec![
            (Col::Status, "Status", 7, false),
            (Col::Prompt, "In", n, true),
            (Col::Reused, "Reuse", n, true),
            (Col::Output, "Out", n, true),
            (Col::TokS, "Tok/s", n, true),
            (Col::Ttft, "TTFT", n, true),
            (Col::Total, "Total", n, true),
        ]
    } else {
        let n = (span.saturating_sub(7) / 3).max(4);
        vec![
            (Col::Status, "Status", 7, false),
            (Col::Prompt, "In", n, true),
            (Col::Output, "Out", n, true),
            (Col::TokS, "Tok/s", n, true),
        ]
    };
    let mut start = left;
    spec.into_iter()
        .map(|(kind, title, width, right)| {
            let column = Column { kind, title, start, width, right };
            start += width;
            column
        })
        .collect()
}

fn table_row(columns: &[Column], cell: impl Fn(&Column) -> Row) -> Row {
    let mut row = Row::new();
    for column in columns {
        let content = cell(column);
        let pad = if column.right {
            column.width.saturating_sub(content.width())
        } else {
            0
        };
        row = row.at(column.start + pad).append(content);
    }
    row
}

fn request_cells(row: &RecentRequest, compact: bool) -> ([String; 8], Tone) {
    let (status, color) = match row.status {
        RequestStatus::Done => ("Done", FG),
        RequestStatus::Error => ("Error", ERROR),
        RequestStatus::Cancelled if compact => ("Cancel", WARN),
        RequestStatus::Cancelled => ("Cancelled", WARN),
        RequestStatus::Rejected if compact => ("Reject", WARN),
        RequestStatus::Rejected => ("Rejected", WARN),
    };
    let t = row.finished_at_ms / 1000;
    let count = |n: Option<usize>| match n {
        Some(v) if compact && v >= 10_000 => format!("{:.1}k", v as f64 / 1000.0),
        Some(v) if compact => v.to_string(),
        Some(v) => theme::group(v),
        None => "—".into(),
    };
    (
        [
            format!("{:02}:{:02}:{:02}", t / 3600 % 24, t / 60 % 60, t % 60),
            status.into(),
            count(row.prompt_tokens),
            count(row.cached_tokens),
            count(row.output_tokens),
            row.decode_tok_s.map_or("—".into(), |v| format!("{v:.1}")),
            row.ttft_ms.map_or("—".into(), duration),
            duration(row.duration_ms as f64),
        ],
        color,
    )
}

pub(crate) fn duration(ms: f64) -> String {
    if ms >= 1000.0 {
        format!("{:.1}s", ms / 1000.0)
    } else {
        format!("{ms:.0}ms")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monitor_accepts_api_key_and_no_color_like_chat_and_bench() {
        let args = ["--url", "http://h:1", "--api-key", "k", "--no-color"].map(String::from);
        assert_eq!(
            parse_options(&args).unwrap(),
            Some(Options {
                url: "http://h:1".into(),
                explicit_url: true,
                api_key: Some("k".into()),
                color: false,
            })
        );
        assert!(!parse_options(&[]).unwrap().unwrap().explicit_url);
        let error = parse_options(&["--bogus".to_owned()]).unwrap_err();
        assert_eq!(error, "unexpected argument for `bare monitor`: --bogus");
    }

    fn spawn_telemetry_server(model: &str, valid: bool) -> (String, u16, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let url = format!("http://{addr}");
        let model = model.to_owned();
        let handle = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(&socket);
            let mut request = String::new();
            while !request.ends_with("\r\n\r\n") {
                if reader.read_line(&mut request).unwrap() == 0 {
                    return;
                }
            }
            let body = if valid {
                let mut snap = snapshot("S", 1000, 42);
                snap.model = model;
                serde_json::to_string(&snap).unwrap()
            } else {
                "{\"not\":\"bare\"}".to_owned()
            };
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
        });
        (url, addr.port(), handle)
    }

    #[test]
    fn parallel_discovery_keeps_only_valid_bare_servers_in_order() {
        let (u1, p1, h1) = spawn_telemetry_server("/models/Qwen4-35B-A3B", true);
        let (u_bad, _, h_bad) = spawn_telemetry_server("other", false);
        let (u2, p2, h2) = spawn_telemetry_server("/models/Muse-Glimmer-1.5-30B-NVFP4", true);
        let found = probe_targets_parallel(
            &[u1.clone(), u_bad, u2.clone()],
            None,
            Duration::from_secs(2),
        );
        h1.join().unwrap();
        h_bad.join().unwrap();
        h2.join().unwrap();
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].0.url, u1);
        assert_eq!(found[0].0.port, p1);
        assert_eq!(found[0].0.model.as_deref(), Some("Qwen4-35B-A3B"));
        assert_eq!(found[1].0.url, u2);
        assert_eq!(found[1].0.port, p2);
        assert_eq!(found[1].0.model.as_deref(), Some("Muse-Glimmer-1.5-30B-NVFP4"));
    }

    #[test]
    fn switching_targets_cycles_clears_state_and_renders_badge_cleanly() {
        let mut dashboard = Dashboard::default();
        let t1 = MonitorTarget {
            url: "http://127.0.0.1:8080".into(),
            authority: "127.0.0.1:8080".into(),
            port: 8080,
            model: Some("Qwen4-35B-A3B".into()),
        };
        let t2 = MonitorTarget {
            url: "http://127.0.0.1:8082".into(),
            authority: "127.0.0.1:8082".into(),
            port: 8082,
            model: Some("Muse-Glimmer-1.5-30B-NVFP4".into()),
        };
        dashboard.merge_targets(vec![t1.clone(), t2.clone()], false);
        let mut snap = snapshot("A", 1000, 100);
        snap.model = "/home/u/Qwen4-35B-A3B".into();
        dashboard.update(Ok(snap));
        dashboard.recent_offset = 1;

        assert_eq!(dashboard.switch_delta(-1).as_deref(), Some("http://127.0.0.1:8082"));
        assert_eq!(dashboard.active_target, 1);
        assert!(dashboard.snapshot.is_none());
        assert!(dashboard.history.is_empty());
        assert_eq!(dashboard.recent_offset, 0);

        let mut muse = snapshot("B", 2000, 50);
        muse.model = "/home/u/Muse-Glimmer-1.5-30B-NVFP4".into();
        dashboard.update(Ok(muse));
        for (width, height) in [(58, 18), (80, 24), (120, 28)] {
            let rows = screen(&dashboard, "http://127.0.0.1:8082", width, height);
            let text = rows.iter().map(Row::plain).collect::<Vec<_>>().join("\n");
            assert!(rows.len() <= height && rows.iter().all(|row| row.width() <= width), "{text}");
            assert!(text.contains("[2/2 · :8082]"), "{width}x{height}:\n{text}");
            assert!(text.contains("model"), "{width}x{height}:\n{text}");
        }

        // Direct jump and wrap-around.
        assert_eq!(dashboard.switch_to(0).as_deref(), Some("http://127.0.0.1:8080"));
        assert_eq!(dashboard.switch_to(0), None);
        assert_eq!(dashboard.switch_to(5), None);
        assert_eq!(dashboard.switch_delta(1).as_deref(), Some("http://127.0.0.1:8082"));
        assert_eq!(dashboard.switch_delta(1).as_deref(), Some("http://127.0.0.1:8080"));

        // Merging a rescan keeps the active offline target pinned instead of jumping.
        dashboard.merge_targets(vec![t2], false);
        assert_eq!(dashboard.targets.len(), 2);
        assert_eq!(dashboard.targets[dashboard.active_target].url, "http://127.0.0.1:8080");
        assert_eq!(t1.url, dashboard.targets[0].url);
    }

    #[test]
    fn embedded_monitor_keeps_serve_footer_without_model_switch_hint() {
        let mut dashboard = Dashboard::embedded(Ink::new(ThemeName::Dark, true));
        dashboard.targets = vec![
            MonitorTarget {
                url: "http://127.0.0.1:8080".into(),
                authority: "127.0.0.1:8080".into(),
                port: 8080,
                model: Some("Qwen4".into()),
            },
            MonitorTarget {
                url: "http://127.0.0.1:8082".into(),
                authority: "127.0.0.1:8082".into(),
                port: 8082,
                model: Some("Muse".into()),
            },
        ];
        dashboard.update(Ok(snapshot("A", 1000, 100)));
        let rows = screen(&dashboard, DEFAULT_URL, 100, 24);
        let text = rows.iter().map(Row::plain).collect::<Vec<_>>().join("\n");
        assert!(!text.contains("[1/2 · :8080]"), "{text}");
        let footer = rows.last().map(Row::plain).unwrap_or_default();
        assert!(footer.contains("m serve") && !footer.contains("model"), "{footer}");
    }
    use bare_server::monitor::UnifiedMemory;
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;

    fn snapshot(instance: &str, sample_ms: u64, output: u64) -> MonitorSnapshot {
        MonitorSnapshot {
            instance_id: instance.into(),
            sample_ms,
            model: "fixture-model".into(),
            solospec_loaded: false,
            max_seq_len: None,
            output_tokens_total: output,
            prefill_tokens_total: None,
            active_requests: 1,
            queued_requests: 0,
            memory: Some(UnifiedMemory {
                total_bytes: 128 << 30,
                available_bytes: 52 << 30,
            }),
            gpu_power_mw: None,
            recent_requests: vec![RecentRequest {
                solospec: None,
                finished_at_ms: 52_328_000,
                status: RequestStatus::Done,
                prompt_tokens: Some(4218),
                cached_tokens: Some(3840),
                output_tokens: Some(512),
                decode_tok_s: Some(98.4),
                accepted_per_round: None,
                ttft_ms: Some(180.0),
                duration_ms: 5400,
            }],
        }
    }

    #[test]
    fn keeps_only_the_last_60_seconds_of_graph_data() {
        let mut dashboard = Dashboard::default();
        for i in 0..50 {
            dashboard.update(Ok(snapshot("A", i * 2_000, i * 100)));
        }
        assert_eq!(dashboard.history.len(), 31);
        assert_eq!(dashboard.history.back().unwrap().output, Some(50.0));
    }

    #[test]
    fn output_chart_labels_the_span_that_fits_on_screen() {
        let mut dashboard = Dashboard::default();
        for i in 0..=60 {
            dashboard.update(Ok(snapshot("A", i * 1000, i * 100)));
        }

        for (width, caption) in [(80, "Aggregate · 33s"), (140, "Aggregate · 26s")] {
            let mut terminal = Terminal::new(TestBackend::new(width, 24)).unwrap();
            terminal
                .draw(|frame| draw(frame, &dashboard, DEFAULT_URL))
                .unwrap();
            let screen = terminal.backend().to_string();
            assert!(screen.contains(caption), "{screen}");
        }
    }

    #[test]
    fn never_calculates_a_rate_across_disconnect_or_restart() {
        let mut dashboard = Dashboard::default();
        dashboard.update(Ok(snapshot("A", 500, 300)));
        let mut second = snapshot("A", 1500, 370);
        second.prefill_tokens_total = Some(1024);
        dashboard.update(Ok(second));
        assert_eq!(dashboard.history.back().unwrap().output, Some(70.0));
        assert_eq!(dashboard.history.back().unwrap().prefill, Some(1024.0));

        dashboard.update(Err("closed".into()));
        dashboard.update(Ok(snapshot("A", 2500, 1000)));
        assert_eq!(dashboard.history.back().unwrap().output, None);

        dashboard.update(Ok(snapshot("B", 3000, 1020)));
        assert_eq!(dashboard.history.len(), 1);
        assert_eq!(dashboard.history.back().unwrap().output, None);
    }

    #[test]
    fn solospec_monitor_distinguishes_loaded_and_recent_drafting() {
        let mut data = serde_json::to_value(snapshot("A", 1000, 300)).unwrap();
        data["solospec_loaded"] = true.into();
        for counts in [serde_json::Value::Null, serde_json::json!({
            "proposed":217,"accepted":55,"trees":7,"sampled":false
        })] {
            data["recent_requests"][0]["solospec"] = counts.clone();
            let mut dashboard = Dashboard::default();
            dashboard.update(Ok(serde_json::from_value(data.clone()).unwrap()));
            for (width, height) in [(58,18), (80,24), (110,28)] {
                let rows = screen(&dashboard, DEFAULT_URL, width, height);
                let text = rows.iter().map(Row::plain).collect::<Vec<_>>().join("\n");
                let expected = if counts.is_null() { "SoloSpec loaded" } else { "55/217 nodes · 7 trees" };
                assert!(text.contains("SoloSpec") && text.contains(expected), "{text}");
                assert!(rows.len() <= height && rows.iter().all(|row| row.width() <= width));
            }
        }
    }

    #[test]
    fn overview_shows_live_tiles_and_request_stats_in_a_terminal() {
        let mut dashboard = Dashboard::default();
        dashboard.update(Ok(snapshot("A", 1000, 300)));
        dashboard.update(Ok(snapshot("A", 2000, 482)));
        for (width, height) in [(80, 24), (58, 18)] {
            let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
            terminal
                .draw(|frame| draw(frame, &dashboard, DEFAULT_URL))
                .unwrap();
            let screen = terminal.backend().to_string().replace(',', "");
            for label in [
                "BARE / MONITOR",
                "182.0 tok/s",
                "76.0 / 128.0 GiB",
                "RECENT REQUESTS",
                "4218",
                "3840",
                "180ms",
                "98.4",
            ] {
                assert!(
                    screen.contains(label),
                    "missing {label:?} at {width}x{height}:\n{screen}"
                );
            }
        }
    }

    #[test]
    fn compact_dashboard_shows_a_request_at_twelve_lines() {
        let mut dashboard = Dashboard::default();
        dashboard.update(Ok(snapshot("A", 1000, 100)));
        let mut terminal = Terminal::new(TestBackend::new(28, 12)).unwrap();
        terminal
            .draw(|frame| draw(frame, &dashboard, DEFAULT_URL))
            .unwrap();
        let screen = terminal.backend().to_string();
        assert!(screen.contains("4218"), "{screen}");
    }

    #[test]
    fn gpu_power_draws_in_the_bottom_right_and_blanks_when_unavailable() {
        let mut dashboard = Dashboard::default();
        let mut reading = serde_json::to_value(snapshot("A", 1000, 100)).unwrap();
        reading["gpu_power_mw"] = serde_json::json!(36_800);
        reading["queued_requests"] = serde_json::json!(2);
        dashboard.update(Ok(serde_json::from_value(reading.clone()).unwrap()));

        let mut terminal = Terminal::new(TestBackend::new(80, 24)).unwrap();
        terminal
            .draw(|frame| draw(frame, &dashboard, DEFAULT_URL))
            .unwrap();
        let screen = terminal.backend().to_string();
        assert!(screen.contains("1 active   ·   2 queued"), "{screen}");
        let mut lines = screen
            .lines()
            .skip_while(|line| !line.contains("GPU POWER"));
        let tile_titles = lines.next().expect("GPU power tile is rendered");
        assert!(
            tile_titles.find("GPU POWER").unwrap() > tile_titles.find("UNIFIED MEMORY").unwrap()
        );
        assert!(lines.next().unwrap().contains("36.8 W"), "{screen}");

        reading["sample_ms"] = serde_json::json!(2000);
        reading.as_object_mut().unwrap().remove("gpu_power_mw");
        dashboard.update(Ok(serde_json::from_value(reading).unwrap()));
        terminal
            .draw(|frame| draw(frame, &dashboard, DEFAULT_URL))
            .unwrap();
        let screen = terminal.backend().to_string();
        let missing = screen
            .lines()
            .skip_while(|line| !line.contains("GPU POWER"))
            .nth(1)
            .unwrap();
        assert!(missing.chars().skip(41).any(|ch| ch == '—'), "{screen}");
        assert!(!screen.contains("36.8 W"), "{screen}");
    }

    #[test]
    fn compact_power_tile_keeps_the_accent_sparkline() {
        let mut dashboard = Dashboard::default();
        let mut reading = snapshot("A", 1000, 100);
        reading.gpu_power_mw = Some(36_800);
        dashboard.update(Ok(reading));

        for width in [58, 80] {
            let mut terminal = Terminal::new(TestBackend::new(width, 18)).unwrap();
            terminal
                .draw(|frame| draw(frame, &dashboard, DEFAULT_URL))
                .unwrap();
            let screen = terminal.backend().to_string();
            let value = screen
                .lines()
                .find(|line| line.contains("POWER"))
                .unwrap();
            assert!(value.contains("36.8 W") && value.contains('▆'), "{screen}");
            assert!(terminal
                .backend()
                .buffer()
                .content()
                .iter()
                .any(|cell| { cell.symbol() == "▆" && cell.fg == ratatui::style::Color::Rgb(34, 211, 238) }));
        }
    }

    #[test]
    fn power_history_keeps_idle_low_and_places_new_samples_on_the_right() {
        let mut dashboard = Dashboard::default();
        let mut terminal = Terminal::new(TestBackend::new(80, 24)).unwrap();
        for (index, (milliwatts, expected)) in [
            (13_300, "·▃"),
            (13_300, "·▃▃"),
            (37_000, "·▃▃▆"),
            (13_300, "·▃▃▆▃"),
        ]
        .into_iter()
        .enumerate()
        {
            let mut reading = snapshot("A", (index as u64 + 1) * 1000, 0);
            reading.gpu_power_mw = Some(milliwatts);
            dashboard.update(Ok(reading));
            terminal
                .draw(|frame| draw(frame, &dashboard, DEFAULT_URL))
                .unwrap();
            let screen = terminal.backend().to_string();
            let graph = screen
                .lines()
                .skip_while(|line| !line.contains("GPU POWER"))
                .nth(2)
                .unwrap();
            assert!(graph.contains(expected), "{screen}");
            assert!(screen.contains("0–50 W"), "{screen}");
        }
    }

    #[test]
    fn older_rows_and_extra_columns_are_available_in_a_narrow_terminal() {
        let mut dashboard = Dashboard::default();
        let mut sample = snapshot("A", 0, 0);
        let mut rows = vec![sample.recent_requests[0].clone(); 32];
        rows[31].cached_tokens = Some(999);
        sample.recent_requests = rows;
        dashboard.update(Ok(sample));
        for _ in 0..31 {
            assert!(dashboard.scroll_recent(1));
        }
        assert!(!dashboard.scroll_recent(1));
        dashboard.more_columns = true;
        let mut terminal = Terminal::new(TestBackend::new(44, 18)).unwrap();
        terminal
            .draw(|frame| draw(frame, &dashboard, DEFAULT_URL))
            .unwrap();
        let screen = terminal.backend().to_string();
        for text in ["32–32 of 32", "999", "180ms", "5.4s"] {
            assert!(screen.contains(text), "{screen}");
        }
    }

    #[test]
    fn wide_screen_matches_the_mockup_columns() {
        let mut dashboard = Dashboard::default();
        let mut reading = snapshot("A", 1000, 100);
        reading.model = "/home/u/Qwen4-35B-A3B".into();
        reading.gpu_power_mw = Some(10_700);
        reading.active_requests = 0;
        dashboard.update(Ok(reading));
        let rows = screen(&dashboard, DEFAULT_URL, 112, 28);
        assert_eq!(rows.len(), 28);
        let text: Vec<String> = rows.iter().map(Row::plain).collect();
        assert!(text[1].starts_with("   BARE / MONITOR    Qwen4-35B-A3B"), "{}", text[1]);
        assert!(text[1].ends_with("● IDLE"), "{}", text[1]);
        assert!(text[3].starts_with("   /home/u/Qwen4-35B-A3B"), "{}", text[3]);
        assert!(text[3].ends_with("0 active   ·   0 queued"), "{}", text[3]);
        assert_eq!(text[5].find("PROMPT PROCESSING"), Some(29));
        assert_eq!(text[5].find("UNIFIED MEMORY"), Some(56));
        assert!(text[9].contains("History · 0–50 W"), "{}", text[9]);
        assert!(text[11].starts_with("    RECENT REQUESTS"), "{}", text[11]);
        assert!(text[13].starts_with("    Time         Status    Prompt     Reused     Output       Tok/s"), "{}", text[13]);
        assert!(text[13].ends_with("TTFT       Total"), "{}", text[13]);
        assert!(text[15].starts_with("    "), "{}", text[15]);
        assert!(text[15].contains("4,218") && text[15].contains('━'), "{}", text[15]);
        assert_eq!(theme::width(&text[15]), 108, "{}", text[15]);
        assert!(text[27].contains("t theme"), "{}", text[27]);
    }

    #[test]
    fn theme_toggle_repaints_in_light_colours() {
        let mut dashboard = Dashboard::default();
        dashboard.ink = Ink { palette: ThemeName::Light.palette(), ..dashboard.ink };
        dashboard.update(Ok(snapshot("A", 1000, 100)));
        let mut terminal = Terminal::new(TestBackend::new(112, 28)).unwrap();
        terminal.draw(|frame| draw(frame, &dashboard, DEFAULT_URL)).unwrap();
        let cell = &terminal.backend().buffer().content()[0];
        assert_eq!(cell.bg, ratatui::style::Color::Rgb(244, 244, 241));
    }

    #[test]
    fn polls_the_telemetry_endpoint_with_the_api_key() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(&mut socket);
            let mut request = String::new();
            while !request.ends_with("\r\n\r\n") {
                assert_ne!(reader.read_line(&mut request).unwrap(), 0);
            }
            assert!(request.starts_with("GET /telemetry/v1 HTTP/1.1\r\n"));
            assert!(request.contains("\r\nAuthorization: Bearer test-key\r\n"));
            let body = serde_json::to_string(&snapshot("A", 1000, 300)).unwrap();
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
        });
        let connection =
            HttpConnection::new(&url, Some("test-key".into()), INTERVAL, INTERVAL).unwrap();
        let snapshot = fetch_snapshot(&connection).unwrap();
        assert_eq!(snapshot.output_tokens_total, 300);
        assert_eq!(snapshot.recent_requests[0].prompt_tokens, Some(4218));
        server.join().unwrap();
    }
}
