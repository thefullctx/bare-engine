//! Interactive HTTP and direct-engine chat, styled in the BARE terminal housestyle.
//!
//! In a colour terminal the screen is painted in the active theme: a start
//! screen (block wordmark in dark, pixel "b" in light) that collapses into a
//! compact header on the first message, `YOU` / `BARE` turns with text in a
//! gutter, and a shaded input row with its own line editor. Without a
//! terminal or colour (`NO_COLOR`, `--no-color`, pipes) it prints plain text.

use std::borrow::Cow;
use std::env;
use std::io::{self, BufRead, BufReader, BufWriter, IsTerminal, Read, Write};
use std::net::{Ipv6Addr, Shutdown, TcpStream, ToSocketAddrs};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use bare_model::{parse_reasoning_effort_str, ModelKind};
use bare_server::{GenerateParams, GenerateStats, InferenceBackend, StreamEvent};
use crossterm::event::{self as term_event, Event, KeyCode, KeyEventKind, KeyModifiers};
use serde_json::{json, Value};
use unicode_width::UnicodeWidthChar;

use crate::theme::{
    self, Ink, Role, Row, ThemeName, Tone, ACCENT, ACCENT_BOLD, ERROR, FG, MUTED, RULE, STRONG,
};
use crate::{
    load_inkling_backend, parse_str_flag, qwen35_cli, qwen_cli, resolve_decode_model, warn_no_spec,
    EngineOptions,
};

pub(crate) const DEFAULT_URL: &str = "http://127.0.0.1:8080";
const SPINNER_TICK: Duration = Duration::from_millis(75);
const DEFAULT_WIDTH: usize = 76;
/// Left margin of every chat line.
const MARGIN: usize = 3;
/// Column where turn text starts, right of the `YOU` / `BARE` labels.
const GUTTER: usize = 12;
/// One step of the start screen collapsing into the compact header.
const COLLAPSE_FRAME: Duration = Duration::from_millis(16);

const HELP: &str = "\
USAGE
    bare chat [--url <http://host:port[/v1]>] [--api-key <key>] [--model <id>] [chat options]
    bare chat <model_dir_or_hf_repo> [engine options] [chat options]

Chat options
    --system <text>  --reasoning-effort <level>  --temperature <float>
    --top-p <float>  --max-tokens <N>  --show-thinking  --no-stats  --no-color
    --theme <dark|light>  (this run only; /theme or `bare theme` saves it)

Standalone engine options
    --spec  --drafter <dflash2|dspark|solospec[:dir]|path>  --draft-steps <auto|1..=7>
    Qwen3.8: --drafter solospec uses greedy decoding; sampling uses the target.
    Muse Glimmer: --drafter <assistant_dir> --temperature 0 enables DFlash-2.
    --mtp <1..=3> (qwen3_5, mutually exclusive with --drafter)
    --fp8-dense  --shortlist-len <N> (default: 65536 Qwen4, 131072 Inkling)  --no-shortlist
    Muse Glimmer drafts from the full 202048-row head; --shortlist-len <N> opts in.
    --max-seq-len <N>  --exact-prefill  --max-mem-gb <N>  --mode <exact|fast>
    --ssd-cache-dir <path>  --ssd-cache-gb <float>
    Muse Glimmer: --drafter dflash2 auto-discovers the sibling assistant;
    --draft-steps <auto|1..=15>  --prefix-slots <auto|N>  --nvfp4-kv
    --adapter <local-file> loads one Muse Glimmer projection edit at startup.
    --vmm-kv  --no-vmm-kv  --vmm-shrink

HTTP mode defaults to BARE_CHAT_URL or http://127.0.0.1:8080, and uses BARE_API_KEY.
Enter /help in chat for interactive commands. End a line with \\ to continue it.";

struct Settings {
    system: Option<String>,
    qwen35: bool,
    muse_glimmer: bool,
    effort: f32,
    temperature: f32,
    top_p: f32,
    max_tokens: usize,
    stats: bool,
    show_thinking: bool,
    /// Model / LoRA adapter selected with `/model` (also sent as `requested_model`).
    model: Option<String>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            system: None,
            qwen35: false,
            muse_glimmer: false,
            effort: 0.0,
            temperature: 0.0,
            top_p: 1.0,
            max_tokens: 2048,
            stats: true,
            show_thinking: false,
            model: None,
        }
    }
}

#[derive(Default)]
struct Options {
    settings: Settings,
    effort_explicit: bool,
    engine: EngineOptions,
    qwen35_flags: qwen35_cli::TargetOnlyFlags,
    mtp: usize,
    model_path: Option<String>,
    url: Option<String>,
    api_key: Option<String>,
    model_id: Option<String>,
    engine_flag: bool,
    no_color: bool,
    help: bool,
    raw_flags: Vec<String>,
}

impl Options {
    fn parse(args: &[String]) -> Result<Self, String> {
        let mut options = Self {
            raw_flags: args.to_vec(),
            ..Default::default()
        };
        let mut i = 0;
        while i < args.len() {
            let flag = args[i].as_str();
            match flag {
                "--url" => options.url = Some(parse_str_flag(args, &mut i, flag)?),
                "--api-key" => options.api_key = Some(parse_str_flag(args, &mut i, flag)?),
                "--model" => options.model_id = Some(parse_str_flag(args, &mut i, flag)?),
                "--system" => options.settings.system = Some(parse_str_flag(args, &mut i, flag)?),
                "--reasoning-effort" => {
                    options.effort_explicit = true;
                    options.settings.effort =
                        parse_reasoning_effort_str(&parse_str_flag(args, &mut i, flag)?)?
                }
                "--temperature" => {
                    options.settings.temperature =
                        temperature(&parse_str_flag(args, &mut i, flag)?)?
                }
                "--top-p" => options.settings.top_p = top_p(&parse_str_flag(args, &mut i, flag)?)?,
                "--max-tokens" => {
                    options.settings.max_tokens = max_tokens(&parse_str_flag(args, &mut i, flag)?)?
                }
                "--show-thinking" => {
                    options.settings.show_thinking = true;
                    options.engine.muse.show_thinking = true;
                }
                "--prefix-slots" => options.engine.muse.prefix_slots =
                    if args.get(i + 1).is_some_and(|v| v == "auto") {
                        i += 1;
                        None
                    } else {
                        Some(crate::parse_u64_flag(args, &mut i, "--prefix-slots")? as usize)
                    },
                "--no-stats" => options.settings.stats = false,
                "--no-color" => options.no_color = true,
                "-h" | "--help" => {
                    options.help = true;
                    return Ok(options);
                }
                "--mtp" | "-mtp" => {
                    options.mtp = crate::parse_mtp_flag(args, &mut i)?;
                    options.engine_flag = true;
                }
                _ if options.engine.parse_flag(args, &mut i)? => {
                    options.qwen35_flags.observe(flag);
                    options.engine_flag = true;
                }
                arg if !arg.starts_with('-') && options.model_path.is_none() => {
                    options.model_path = Some(arg.into())
                }
                arg => return Err(format!("unexpected argument for `bare chat`: {arg}")),
            }
            i += 1;
        }
        if options.http_mode() && options.engine_flag {
            return Err(
                "engine flags require standalone mode: bare chat <model_dir_or_hf_repo>".into(),
            );
        }
        if !options.http_mode() && (options.api_key.is_some() || options.model_id.is_some()) {
            return Err("--api-key and --model apply to HTTP mode only".into());
        }
        Ok(options)
    }

    fn http_mode(&self) -> bool {
        self.url.is_some() || self.model_path.is_none()
    }
}

fn temperature(text: &str) -> Result<f32, String> {
    text.parse::<f32>()
        .ok()
        .filter(|n| n.is_finite() && *n >= 0.0)
        .ok_or_else(|| "temperature must be a finite number at least 0".into())
}

fn top_p(text: &str) -> Result<f32, String> {
    text.parse::<f32>()
        .ok()
        .filter(|n| (0.0..=1.0).contains(n))
        .ok_or_else(|| "top-p must be between 0 and 1".into())
}

fn max_tokens(text: &str) -> Result<usize, String> {
    text.parse::<usize>()
        .ok()
        .filter(|n| *n > 0)
        .ok_or_else(|| "max-tokens must be a positive integer".into())
}

pub(crate) fn run(args: &[String]) -> Result<(), String> {
    let mut options = Options::parse(args)?;
    if options.help {
        println!("{HELP}");
        return Ok(());
    }
    let mode = if options.http_mode() {
        let url = options
            .url
            .clone()
            .or_else(|| env::var("BARE_CHAT_URL").ok().filter(|s| !s.is_empty()));
        let api_key = options
            .api_key
            .clone()
            .or_else(|| env::var("BARE_API_KEY").ok().filter(|s| !s.is_empty()));
        let http = HttpClient::connect(
            url.as_deref().unwrap_or(DEFAULT_URL),
            api_key,
            options.model_id.clone(),
        )?;
        if !options.effort_explicit {
            if let Some(effort) = http.default_effort {
                options.settings.effort = effort;
            }
        }
        Transport::Http(http)
    } else {
        let model = options
            .model_path
            .as_deref()
            .expect("standalone has a model path");
        let engine = &options.engine;
        let (dir, kind) = resolve_decode_model(
            Path::new(model), &engine.drafter_choice, engine.use_spec, options.mtp,
        )?;
        crate::check_model_flags(kind, engine.draft_steps, engine.muse.adapter.as_deref())?;
        crate::check_qwen4_shortlist(kind, engine.shortlist_len, engine.no_shortlist)?;
        if engine.fp8_trunk && kind != ModelKind::NemoChonk {
            return Err("--fp8-trunk requires NemoChonk".into());
        }
        engine.muse.codrafter.check_model(kind)?;
        crate::muse_glimmer_cli::check_codrafter(engine.muse.use_codrafter, kind)?;
        crate::muse_glimmer_cli::check_verify_width(engine.muse.verify_width, kind)?;
        let ssd = engine.ssd_config()?;
        let (backend, max_seq_len): (Box<dyn InferenceBackend>, _) = match kind {
            ModelKind::MuseGlimmer => {
                crate::muse_glimmer_cli::check_flags(&options.raw_flags, engine.use_spec)?;
                options.settings.muse_glimmer = true;
                if !options.effort_explicit {
                    options.settings.effort = crate::muse_glimmer_cli::DEFAULT_EFFORT;
                }
                crate::muse_glimmer_cli::effort_name(options.settings.effort)?;
                let backend = crate::muse_glimmer_cli::Backend::for_chat(&dir, model.to_owned(), engine)?;
                let len = backend.capacity();
                (Box::new(backend), len)
            }
            ModelKind::Qwen35 => {
                options.qwen35_flags.check_serving()?;
                bare_model::tokenizer::Qwen35ChatTemplate::validate_effort(options.settings.effort)?;
                options.settings.qwen35 = true;
                let accelerator = crate::qwen_accelerator(
                    &engine.drafter_choice, engine.use_spec, options.mtp,
                )?;
                qwen35_cli::load_chat(
                    &dir, model.to_owned(), engine.max_seq_len, engine.mem_cfg.clone(), &accelerator,
                    ssd.or_else(bare_model::prefix_cache::ssd_cache::SsdCacheConfig::from_env),
                )?
            }
            ModelKind::Inkling => {
                let (backend, _) = load_inkling_backend(dir, engine, Some(1), 1, ssd)?;
                let max_seq_len = backend.engine.max_seq_len();
                (Box::new(backend), max_seq_len)
            }
            ModelKind::Qwen3Moe => {
                warn_no_spec(engine.use_spec, engine.draft_steps);
                let (q, prefix, _) =
                    qwen_cli::load_for_serve(&dir, engine.qwen_options(), Some(1), ssd)?;
                let max_seq_len = q.engine.max_seq_len;
                (
                    Box::new(qwen_cli::QwenBackend::new(q, prefix, model.to_owned())?),
                    max_seq_len,
                )
            }
            ModelKind::NemoChonk => {
                options.settings.effort =
                    crate::nemochonk_cli::chat_effort(options.settings.effort, options.effort_explicit);
                if engine.fp8_dense {
                    return Err("--fp8-dense does not apply to NemoChonk; use --fp8-trunk".into());
                }
                let use_mtp = crate::nemochonk_mtp(&engine.drafter_choice, engine.use_spec)?;
                let mut opts = crate::nemochonk_cli::NemoChonkCliOptions::from_vmm_env();
                opts.max_seq_len = engine.max_seq_len;
                opts.max_mem_gb = engine
                    .mem_cfg
                    .max_mem_bytes
                    .map(|bytes| bytes as f64 / (1u64 << 30) as f64);
                opts.exec_mode = engine.exec_mode;
                opts.fp8_trunk = engine.fp8_trunk;
                opts.use_mtp = use_mtp;
                opts.prefix_slots = engine.muse.prefix_slots;
                opts.ssd_cache = ssd;
                opts.reasoning_effort = crate::nemochonk_cli::parse_reasoning_effort(None)?;
                let (backend, max_seq_len) =
                    crate::nemochonk_cli::chat_nemochonk(&dir, model.to_owned(), &opts)?;
                (Box::new(backend), max_seq_len)
            }
            ModelKind::Qwen4Moe => {
                let mut q4_opts = crate::qwen4_cli_opts(
                    engine.fp8_dense,
                    engine.use_spec,
                    &engine.drafter_choice,
                    engine.max_seq_len,
                    1,
                    &engine.mem_cfg,
                    None,
                );
                q4_opts.draft_steps = engine.draft_steps;
                q4_opts.shortlist_len = engine.shortlist_for_qwen4();
                q4_opts.no_shortlist = engine.no_shortlist;
                q4_opts.ssd_cache = ssd.clone();
                q4_opts.lora_flags = engine.lora_flags.clone();
                let (backend, max_len) =
                    crate::qwen4_cli::load_serve_backend(&dir, model.to_owned(), &q4_opts)?;
                (Box::new(backend), max_len)
            }
        };
        Transport::Direct {
            backend,
            max_seq_len,
        }
    };
    let stdin = io::stdin();
    let stdout = io::stdout();
    let stdout_tty = stdout.is_terminal();
    let interactive = stdin.is_terminal() && stdout_tty;
    let color = stdout_tty && !options.no_color && env::var_os("NO_COLOR").is_none();
    let (cols, rows) = terminal_size(stdout_tty);
    let display = Display {
        prompt: interactive,
        color,
        animate: interactive && color,
        width: chat_width(cols),
        height: rows.unwrap_or(24),
        ink: if color {
            Ink::new(theme::active(), true)
        } else {
            Ink::plain()
        },
    };
    let screen = ScreenGuard {
        active: display.rich(),
    };
    // One `write()` per flush (prompt, chunk and turn boundaries), not per
    // character streamed through `Flow`.
    let mut out = BufWriter::new(stdout);
    let result = repl(mode, options.settings, &mut stdin.lock(), &mut out, display);
    let flushed = out.flush();
    // Restore the terminal only after everything buffered has been written.
    drop(screen);
    result.and(flushed).map_err(|e| e.to_string())
}

fn terminal_size(is_tty: bool) -> (Option<usize>, Option<usize>) {
    if !is_tty {
        return (None, None);
    }
    crossterm::terminal::size()
        .map(|(w, h)| (Some(usize::from(w)), Some(usize::from(h))))
        .unwrap_or((None, None))
}

fn chat_width(cols: Option<usize>) -> usize {
    cols.map_or(DEFAULT_WIDTH, |w| w.clamp(48, 100))
}

/// Gives the terminal back as it was: raw mode off, cursor shown, own colours.
struct ScreenGuard {
    active: bool,
}

impl Drop for ScreenGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = crossterm::terminal::disable_raw_mode();
            let mut out = io::stdout();
            let _ = write!(out, "\x1b[?25h\x1b[?2004l\x1b[0m");
            let _ = out.flush();
        }
    }
}

enum Transport {
    Http(HttpClient),
    Direct {
        backend: Box<dyn InferenceBackend>,
        max_seq_len: usize,
    },
}

impl Transport {
    fn base_model_id(&self) -> &str {
        match self {
            Self::Http(http) => &http.base_model,
            Self::Direct { backend, .. } => backend.model_id(),
        }
    }

    fn active_model_label(&self, selected: Option<&str>) -> String {
        let base = short_model_name(self.base_model_id());
        match selected {
            Some(sel) if !sel.is_empty() && sel != "base" && short_model_name(sel) != base => {
                format!("{base} · {}", short_model_name(sel))
            }
            _ => base,
        }
    }

    /// `connected` or `standalone`.
    fn status_word(&self) -> &'static str {
        match self {
            Self::Http(_) => "connected",
            Self::Direct { .. } => "standalone",
        }
    }

    /// Full URL, or `standalone`.
    fn origin_label(&self) -> String {
        match self {
            Self::Http(http) => http.connection.endpoint.url(),
            Self::Direct { .. } => "standalone".to_owned(),
        }
    }

    /// `host:port`, or `local engine`.
    fn server_label(&self) -> String {
        match self {
            Self::Http(http) => display_text(&http.connection.endpoint.authority).into_owned(),
            Self::Direct { .. } => "local engine".to_owned(),
        }
    }

    fn available_models(&self) -> &[String] {
        match self {
            Self::Http(http) => &http.available_models,
            Self::Direct { .. } => &[],
        }
    }

    fn set_model(&mut self, model: Option<&str>) {
        if let Some(id) = model {
            if let Self::Http(http) = self {
                if id == "base" {
                    http.model = http.base_model.clone();
                } else {
                    http.model = id.to_owned();
                }
            }
        }
    }

    fn finish_turn(&mut self) {
        if let Self::Direct { backend, .. } = self {
            let _ = backend.after_turn();
        }
    }

    fn turn(
        &mut self,
        history: &[Value],
        settings: &Settings,
        cancel: &CancelToken,
        event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        match self {
            Self::Http(http) => http.turn(history, settings, cancel, event),
            Self::Direct {
                backend,
                max_seq_len,
            } => backend.generate_stream(
                &GenerateParams {
                    requested_model: settings.model.clone(),
                    prompt_ids: None,
                    unsupported_options: Vec::new(),
                    prompt: history
                        .last()
                        .and_then(|m| m["content"].as_str())
                        .unwrap_or_default()
                        .into(),
                    messages: history.to_vec(),
                    tools: None,
                    tool_choice: None,
                    is_chat: true,
                    max_tokens: settings.max_tokens.min(*max_seq_len),
                    temperature: settings.temperature,
                    top_p: settings.top_p,
                    top_k: 0,
                    min_p: 0.0,
                    presence_penalty: 0.0,
                    repetition_penalty: 1.0,
                    seed: None,
                    stop: Vec::new(),
                    reasoning_effort: settings.effort,
                    image_urls: Vec::new(),
                    response_format: Default::default(),
                    refusal_guard: true,
                    choice_index: 0,
                    choice_count: 1,
                    retain_prompt: false,
                },
                event,
            ),
        }
    }
}

#[derive(Clone, Copy)]
struct Display {
    /// stdin and stdout are both terminals.
    prompt: bool,
    color: bool,
    animate: bool,
    width: usize,
    height: usize,
    ink: Ink,
}

impl Default for Display {
    fn default() -> Self {
        Self {
            prompt: false,
            color: false,
            animate: false,
            width: DEFAULT_WIDTH,
            height: 24,
            ink: Ink::plain(),
        }
    }
}

impl Display {
    /// A painted, interactive screen: full-screen background, the input row
    /// editor and the start-screen collapse.
    fn rich(&self) -> bool {
        self.prompt && self.color
    }

    /// Right edge of the content.
    fn end(&self) -> usize {
        self.width.saturating_sub(MARGIN)
    }

    fn put(&self, out: &mut impl Write, row: Row) -> io::Result<()> {
        writeln!(out, "{}", row.line(&self.ink))
    }

    fn blank(&self, out: &mut impl Write) -> io::Result<()> {
        writeln!(out, "{}", self.ink.eol())
    }
}

#[derive(Clone)]
struct LastThought {
    text: String,
    secs: f64,
    tokens: ThoughtTokens,
}

/// A thinking-block token count: exact from the backend's tokenizer, or a
/// character-based estimate for servers that do not report one. Estimates
/// render with a leading `~` so they are never mistaken for exact counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ThoughtTokens {
    count: usize,
    exact: bool,
}

impl std::fmt::Display for ThoughtTokens {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let approx = if self.exact { "" } else { "~" };
        write!(f, "{approx}{} tok", self.count)
    }
}

fn short_model_name(raw: &str) -> String {
    let cleaned = display_text(raw);
    let trimmed = cleaned.trim_end_matches('/');
    Path::new(trimmed)
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| trimmed.to_owned())
}

fn effort_label(effort: f32) -> Cow<'static, str> {
    if effort <= 0.0 {
        Cow::Borrowed("off")
    } else if (effort - 0.1).abs() < 1e-3 {
        Cow::Borrowed("minimal")
    } else if (effort - 0.2).abs() < 1e-3 {
        Cow::Borrowed("low")
    } else if (effort - 0.7).abs() < 1e-3 {
        Cow::Borrowed("medium")
    } else if (effort - 0.9).abs() < 1e-3 {
        Cow::Borrowed("high")
    } else if (effort - 0.99).abs() < 1e-3 {
        Cow::Borrowed("max")
    } else {
        Cow::Owned(format!("{effort:.2}"))
    }
}

// Model output can include terminal control characters. Keep the original
// text in chat history while removing controls from the display.
fn display_text(text: &str) -> Cow<'_, str> {
    let unsafe_control = |c: char| c.is_control() && !matches!(c, '\n' | '\t');
    if text.chars().any(unsafe_control) {
        return Cow::Owned(text.chars().filter(|&c| !unsafe_control(c)).collect());
    }
    Cow::Borrowed(text)
}

fn char_width(ch: char) -> usize {
    UnicodeWidthChar::width(ch).unwrap_or(0)
}

/// Word-wraps `text` to `width` columns (long words are split).
fn wrap(text: &str, width: usize) -> Vec<String> {
    let width = width.max(8);
    let mut lines = Vec::new();
    for paragraph in text.split('\n') {
        let mut line = String::new();
        let mut used = 0;
        for word in paragraph.split(' ') {
            let w = theme::width(word);
            if used > 0 && used + 1 + w > width {
                lines.push(std::mem::take(&mut line));
                used = 0;
            } else if used > 0 {
                line.push(' ');
                used += 1;
            }
            for ch in word.chars() {
                let cw = char_width(ch);
                if used + cw > width {
                    lines.push(std::mem::take(&mut line));
                    used = 0;
                }
                line.push(ch);
                used += cw;
            }
        }
        lines.push(line);
    }
    lines
}

// ---------------------------------------------------------------------------
// Screen pieces
// ---------------------------------------------------------------------------

fn settings_parts(settings: &Settings) -> [String; 3] {
    [
        format!("effort {}", effort_label(settings.effort)),
        format!("temp {}", settings.temperature),
        format!("max {}", settings.max_tokens),
    ]
}

/// `BARE / CHAT   model                      ●  127.0.0.1:8080`, a rule, a blank.
fn header_rows(transport: &Transport, settings: &Settings, display: &Display) -> Vec<Row> {
    let end = display.end();
    let model = transport.active_model_label(settings.model.as_deref());
    let right = Row::new()
        .text("●  ", ACCENT)
        .text(transport.server_label(), ACCENT);
    let model_col = MARGIN + 14;
    let room = end.saturating_sub(model_col + right.width() + 2);
    vec![
        Row::new(),
        Row::new()
            .gap(MARGIN)
            .text("BARE", ACCENT_BOLD)
            .text(" / ", MUTED)
            .text("CHAT", MUTED)
            .at(model_col)
            .text(theme::clip(&model, room), STRONG)
            .right(right, end),
        Row::new().gap(MARGIN).text("─".repeat(end - MARGIN), RULE),
        Row::new(),
    ]
}

/// The start screen: block wordmark (dark), pixel "b" (light), or the
/// compact header when the terminal is small or plain.
fn start_rows(transport: &Transport, settings: &Settings, display: &Display) -> Vec<Row> {
    let width = display.width;
    let end = display.end();
    let model = transport.active_model_label(settings.model.as_deref());
    let [effort, temp, max] = settings_parts(settings);
    let status = Row::new()
        .text("● ", ACCENT)
        .text(transport.status_word(), ACCENT);
    if !display.color || display.height < 22 || width < 60 {
        let mut rows = header_rows(transport, settings, display);
        rows.push(
            Row::new()
                .gap(MARGIN)
                .text(format!("{effort} · {temp} · {max}"), MUTED)
                .right(Row::new().text(transport.origin_label(), MUTED), end),
        );
        return rows;
    }
    let mut rows = vec![Row::new(), Row::new(), Row::new()];
    if display.ink.palette.name == ThemeName::Light && width >= 84 {
        for (i, logo) in theme::logo_rows().into_iter().enumerate() {
            let left = Row::new().gap(6).append(logo).at(30);
            let label = |left: &Row, name: &str| left.clone().text(name, MUTED).at(45);
            let room = end.saturating_sub(45);
            rows.push(match i {
                0 => left.text("B A R E   /   C H A T", STRONG).right(status.clone(), end),
                2 => left.text("─".repeat(end - 30), RULE),
                4 => label(&left, "Model").text(theme::clip(&model, room), STRONG),
                6 => label(&left, "Endpoint").text(theme::clip(&transport.origin_label(), room), FG),
                8 => label(&left, "Settings").text(format!("{effort}    {temp}    {max}"), FG),
                _ => left,
            });
        }
        rows.extend([Row::new(), Row::new()]);
        return rows;
    }
    let side = width >= 88;
    let info_col = end.saturating_sub(31).max(54);
    let room = end.saturating_sub(info_col + 9);
    let info = [
        Some(
            Row::new()
                .text("model", MUTED)
                .at(9)
                .text(theme::clip(&model, room), FG),
        ),
        None,
        Some(
            Row::new()
                .text("server", MUTED)
                .at(9)
                .text(theme::clip(&transport.server_label(), room), FG),
        ),
        None,
        Some(Row::new().text("status", MUTED).at(9).append(status)),
    ];
    for (i, line) in theme::WORDMARK.iter().enumerate() {
        let mut row = Row::new().gap(MARGIN + 1).text(*line, FG);
        if i == 4 {
            row = row.text("   / CHAT", ACCENT_BOLD);
        }
        if let (true, Some(info)) = (side, &info[i]) {
            row = row.at(info_col).append(info.clone());
        }
        rows.push(row);
    }
    rows.push(Row::new());
    if !side {
        for info in info.into_iter().flatten() {
            rows.push(Row::new().gap(MARGIN + 1).append(info));
        }
    }
    rows.push(Row::new());
    rows.push(Row::new().gap(MARGIN).text("─".repeat(end - MARGIN), RULE));
    rows.push(
        Row::new()
            .gap(MARGIN + 1)
            .text(format!("{effort}   ·   {temp}   ·   {max}"), MUTED)
            .right(Row::new().text("Run it bare.", ACCENT), end),
    );
    rows.extend([Row::new(), Row::new()]);
    rows
}

fn hint_row(display: &Display) -> Row {
    let row = Row::new()
        .gap(MARGIN)
        .text("/help", ACCENT)
        .text(" commands", MUTED);
    if display.width < 56 {
        return row;
    }
    row.at(22)
        .text("/model", ACCENT)
        .text(" LoRA", MUTED)
        .at(38)
        .text("\\", ACCENT)
        .text(" multiline", MUTED)
}

/// `YOU       text`, wrapped under the gutter.
fn you_rows(text: &str, display: &Display) -> Vec<Row> {
    let room = display.end().saturating_sub(GUTTER);
    wrap(&display_text(text), room)
        .into_iter()
        .enumerate()
        .map(|(i, line)| {
            let row = if i == 0 {
                Row::new().gap(MARGIN).text("YOU", MUTED)
            } else {
                Row::new()
            };
            row.at(GUTTER).text(line, STRONG)
        })
        .collect()
}

fn bare_label() -> Row {
    Row::new().gap(MARGIN).text("BARE", ACCENT_BOLD).at(GUTTER)
}

fn render_thought_block(
    out: &mut impl Write,
    thought: &LastThought,
    display: &Display,
    indent: usize,
) -> io::Result<()> {
    let cleaned = display_text(&thought.text);
    let head = format!("┌─ thinking · {:.1}s · {}", thought.secs, thought.tokens);
    display.put(out, Row::new().gap(indent).text(head, MUTED))?;
    let room = display.end().saturating_sub(indent + 2);
    for line in cleaned.trim_end_matches('\n').split('\n') {
        let parts = if display.color { wrap(line, room) } else { vec![line.to_owned()] };
        for part in parts {
            display.put(
                out,
                Row::new()
                    .gap(indent)
                    .text("│", RULE)
                    .text(format!(" {part}"), MUTED),
            )?;
        }
    }
    display.put(out, Row::new().gap(indent).text("└─", RULE))
}

fn collapsed_thought_row(secs: f64, tokens: ThoughtTokens) -> Row {
    Row::new().text("▸ ", ACCENT).text(
        format!("thought for {secs:.1}s · {tokens}  (/think to expand)"),
        MUTED,
    )
}

fn reset_history(history: &mut Vec<Value>, settings: &Settings) {
    history.clear();
    if let Some(system) = &settings.system {
        history.push(json!({"role":"system","content":system}));
    }
}

fn status_notice(out: &mut impl Write, display: &Display, text: &str) -> io::Result<()> {
    display.put(
        out,
        Row::new().gap(MARGIN).text("● ", ACCENT).text(text, MUTED),
    )
}

fn error_notice(out: &mut impl Write, display: &Display, text: &str) -> io::Result<()> {
    display.put(
        out,
        Row::new().gap(MARGIN).text("! ", ERROR).text(text, FG),
    )
}

/// Two labelled columns (or stacked when narrow): `/help`, `/model`.
fn render_columns(
    out: &mut impl Write,
    display: &Display,
    left: (&str, &[(String, String)]),
    right: Option<(&str, &[(String, String)])>,
) -> io::Result<()> {
    let end = display.end();
    let side = right.is_some() && display.width >= 84;
    let half = MARGIN + (end - MARGIN) / 2 + 1;
    let column = |title: &str, items: &[(String, String)], start: usize, stop: usize| {
        let mut rows = vec![Row::new().text(title, MUTED)];
        let key_w = items.iter().map(|(k, _)| theme::width(k)).max().unwrap_or(0) + 3;
        for (key, value) in items {
            rows.push(
                Row::new()
                    .text(key.clone(), ACCENT)
                    .at(key_w)
                    .text(theme::clip(value, stop.saturating_sub(start + key_w)), FG),
            );
        }
        rows
    };
    display.blank(out)?;
    if side {
        let (rt, ri) = right.expect("side needs a right column");
        let l = column(left.0, left.1, MARGIN, half - 2);
        let r = column(rt, ri, half, end);
        for i in 0..l.len().max(r.len()) {
            let mut row = Row::new().gap(MARGIN);
            if let Some(cell) = l.get(i) {
                row = row.append(cell.clone());
            }
            if let Some(cell) = r.get(i) {
                row = row.at(half).append(cell.clone());
            }
            display.put(out, row)?;
        }
    } else {
        for (i, (title, items)) in std::iter::once(left).chain(right).enumerate() {
            if i > 0 {
                display.blank(out)?;
            }
            for cell in column(title, items, MARGIN, end) {
                display.put(out, Row::new().gap(MARGIN).append(cell))?;
            }
        }
    }
    display.blank(out)
}

/// What a slash command asks the REPL to do next.
#[derive(Debug, PartialEq, Eq)]
enum Next {
    Continue,
    Exit,
    /// Redraw the screen (after `/clear` or a theme change).
    Redraw,
}

#[allow(clippy::too_many_arguments)]
fn command(
    text: &str,
    settings: &mut Settings,
    history: &mut Vec<Value>,
    last_thought: Option<&LastThought>,
    base_model: &str,
    available_models: &[String],
    display: &mut Display,
    out: &mut impl Write,
) -> io::Result<Next> {
    let (name, arg) = text.split_once(char::is_whitespace).unwrap_or((text, ""));
    let arg = arg.trim();
    let mut next = Next::Continue;
    match name {
        "/exit" | "/quit" => return Ok(Next::Exit),
        "/help" => {
            if arg == "checkpoints" {
                for line in crate::chat_checkpoints::CHAT_CHECKPOINT_HELP.lines() {
                    status_notice(out, display, line)?;
                }
                return Ok(Next::Continue);
            }
            let pair = |k: &str, v: &str| (k.to_owned(), v.to_owned());
            let commands = [
                pair("/model [id|url]", "list or switch served model"),
                pair("/save /load", "checkpoints (/help checkpoints)"),
                pair("/think [mode]", "expand or toggle"),
                pair("/effort [lvl]", "off, minimal, low, medium, high, xhigh, max"),
                pair("/temp <n>", "sampling temperature"),
                pair("/max-tokens", "max output tokens"),
                pair("/system <txt>", "set or clear system"),
                pair("/theme [name]", "dark or light, saved"),
                pair("/clear /stats", "reset or toggle"),
                pair("/exit /quit", "leave bare chat"),
            ];
            let active_model = match settings.model.as_deref() {
                Some(sel) if !sel.is_empty() && sel != "base" => {
                    format!("{} ({})", short_model_name(base_model), short_model_name(sel))
                }
                _ => format!("{} (base)", short_model_name(base_model)),
            };
            let thinking_mode = if settings.show_thinking {
                "expanded"
            } else {
                "collapsed"
            };
            let session = [
                pair("Model", &active_model),
                pair(
                    "Effort",
                    &format!("{} ({})", effort_label(settings.effort), settings.effort),
                ),
                pair(
                    "Temp / top-p",
                    &format!("{} / {}", settings.temperature, settings.top_p),
                ),
                pair("Max tokens", &settings.max_tokens.to_string()),
                pair("Thinking", thinking_mode),
                pair("Stats", if settings.stats { "on" } else { "off" }),
                pair("Theme", display.ink.palette.name.as_str()),
                pair(
                    "System",
                    settings.system.as_deref().unwrap_or("(unset)"),
                ),
            ];
            render_columns(out, display, ("COMMANDS", &commands[..]), Some(("SESSION", &session[..])))?;
        }
        "/think" => match arg {
            "" => {
                if let Some(thought) = last_thought {
                    render_thought_block(out, thought, display, MARGIN)?;
                } else {
                    status_notice(
                        out,
                        display,
                        "No reasoning in the last turn (set /effort low|medium|high, or /think always).",
                    )?;
                }
            }
            "always" | "on" | "show" | "open" | "expand" => {
                settings.show_thinking = true;
                status_notice(out, display, "Thinking display expanded")?;
            }
            "collapse" | "collapsed" | "off" | "hide" => {
                settings.show_thinking = false;
                status_notice(out, display, "Thinking display collapsed")?;
            }
            _ => error_notice(out, display, "Usage /think [always|collapse]")?,
        },
        "/effort" => match if arg.is_empty() {
            Ok(settings.effort)
        } else {
            parse_reasoning_effort_str(arg).and_then(|effort| {
                if settings.qwen35 {
                    bare_model::tokenizer::Qwen35ChatTemplate::validate_effort(effort)?;
                }
                if settings.muse_glimmer {
                    crate::muse_glimmer_cli::effort_name(effort)?;
                }
                Ok(effort)
            })
        } {
            Ok(effort) => {
                settings.effort = effort;
                status_notice(
                    out,
                    display,
                    &format!("Reasoning effort {} ({effort})", effort_label(effort)),
                )?;
            }
            Err(e) => error_notice(out, display, &e)?,
        },
        "/temp" => match temperature(arg) {
            Ok(n) => {
                settings.temperature = n;
                status_notice(out, display, &format!("Temperature {n}"))?;
            }
            Err(e) => error_notice(out, display, &e)?,
        },
        "/max-tokens" => match max_tokens(arg) {
            Ok(n) => {
                settings.max_tokens = n;
                status_notice(out, display, &format!("Max tokens {n}"))?;
            }
            Err(e) => error_notice(out, display, &e)?,
        },
        "/system" if !arg.is_empty() => {
            settings.system = (arg != "clear").then(|| arg.to_owned());
            reset_history(history, settings);
            status_notice(
                out,
                display,
                &format!(
                    "System prompt {}. Conversation cleared.",
                    if settings.system.is_some() {
                        "set"
                    } else {
                        "cleared"
                    }
                ),
            )?;
        }
        "/system" => error_notice(out, display, "Usage /system <text|clear>")?,
        "/clear" | "/reset" => {
            reset_history(history, settings);
            if display.rich() {
                next = Next::Redraw;
            }
            status_notice(out, display, "Conversation cleared.")?;
        }
        "/stats" => {
            settings.stats = !settings.stats;
            status_notice(
                out,
                display,
                &format!("Stats {}", if settings.stats { "on" } else { "off" }),
            )?;
        }
        "/theme" => match arg {
            "" => status_notice(
                out,
                display,
                &format!(
                    "Theme {} · /theme dark or /theme light to change",
                    display.ink.palette.name.as_str()
                ),
            )?,
            name => match ThemeName::parse(name) {
                Some(chosen) => {
                    let saved = theme::save(chosen);
                    if display.color {
                        display.ink = Ink::new(chosen, true);
                    }
                    theme::set_active(chosen);
                    if display.rich() {
                        next = Next::Redraw;
                    }
                    match saved {
                        Ok(path) => status_notice(
                            out,
                            display,
                            &format!("Theme {} · saved to {}", chosen.as_str(), theme::tilde(&path)),
                        )?,
                        Err(e) => error_notice(
                            out,
                            display,
                            &format!("Theme {} for this session · could not save: {e}", chosen.as_str()),
                        )?,
                    }
                }
                None => error_notice(out, display, "Usage /theme [dark|light]")?,
            },
        },
        "/model" => {
            if arg.is_empty() {
                let active_raw = settings.model.as_deref().unwrap_or("(base)");
                if available_models.is_empty() {
                    status_notice(out, display, &format!("Active model {active_raw}"))?;
                } else {
                    let active_effective = match settings.model.as_deref() {
                        Some(m) if m != "base" => m,
                        _ => base_model,
                    };
                    let rows: Vec<(String, String)> = available_models
                        .iter()
                        .map(|id| {
                            let mark = if id == active_effective { "●" } else { "○" };
                            let role = if id == base_model { "base" } else { "LoRA" };
                            (format!("{mark} {}", short_model_name(id)), role.to_owned())
                        })
                        .collect();
                    let title = format!("MODELS AND LORA ADAPTERS · Active model {active_raw}");
                    render_columns(out, display, (title.as_str(), &rows[..]), None)?;
                }
            } else {
                settings.model = Some(arg.to_owned());
                status_notice(out, display, &format!("Switched to model {arg}"))?;
            }
        }
        _ => error_notice(out, display, &format!("Unknown command {name}. Enter /help for commands."))?,
    }
    out.flush()?;
    Ok(next)
}

/// Plain line input (pipes and tests): `❯` prompts when interactive.
fn read_prompt(
    input: &mut impl BufRead,
    out: &mut impl Write,
    display: &Display,
    on_prompt_visible: &mut dyn FnMut(),
) -> io::Result<Option<String>> {
    let mut text = String::new();
    let mut line = String::new();
    loop {
        if display.prompt {
            if text.is_empty() {
                write!(out, "\n {} ", display.ink.paint("❯", ACCENT_BOLD))?;
            } else {
                write!(out, " {} ", display.ink.paint("·", MUTED))?;
            }
            out.flush()?;
        }
        if text.is_empty() {
            on_prompt_visible();
        }
        line.clear();
        if input.read_line(&mut line)? == 0 {
            return Ok((!text.is_empty()).then_some(text));
        }
        let line = line.trim_end_matches(['\n', '\r']);
        if let Some(part) = line.strip_suffix('\\') {
            text.push_str(part);
            text.push('\n');
        } else {
            text.push_str(line);
            return Ok(Some(text));
        }
    }
}

// ---------------------------------------------------------------------------
// Input row editor (rich terminals)
// ---------------------------------------------------------------------------

/// Raw mode, bracketed paste and a hidden terminal cursor (the editor draws
/// its own accent block) for as long as the editor is reading.
struct RawInput;

impl RawInput {
    fn enter(out: &mut impl Write) -> io::Result<Self> {
        crossterm::terminal::enable_raw_mode()?;
        write!(out, "\x1b[?2004h\x1b[?25l")?;
        Ok(Self)
    }
}

impl Drop for RawInput {
    fn drop(&mut self) {
        let mut out = io::stdout();
        let _ = write!(out, "\x1b[?2004l\x1b[?25h");
        let _ = out.flush();
        let _ = crossterm::terminal::disable_raw_mode();
    }
}

#[derive(Default)]
struct LineEditor {
    history: Vec<String>,
}

/// The editable text: lines of characters and a cursor.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Buffer {
    lines: Vec<Vec<char>>,
    row: usize,
    col: usize,
}

impl Buffer {
    fn new() -> Self {
        Self {
            lines: vec![Vec::new()],
            row: 0,
            col: 0,
        }
    }

    fn from_text(text: &str) -> Self {
        let lines: Vec<Vec<char>> = text.split('\n').map(|l| l.chars().collect()).collect();
        let row = lines.len() - 1;
        let col = lines[row].len();
        Self { lines, row, col }
    }

    fn is_empty(&self) -> bool {
        self.lines.iter().all(Vec::is_empty)
    }

    fn text(&self) -> String {
        self.lines
            .iter()
            .map(|l| l.iter().collect::<String>())
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn line(&mut self) -> &mut Vec<char> {
        &mut self.lines[self.row]
    }

    /// Inserts typed or pasted text. Terminals send pasted line breaks as
    /// `\r` (or `\r\n`), so both count as one new line, like `\n`.
    fn insert(&mut self, text: &str) {
        let mut after_cr = false;
        for ch in text.chars() {
            let was_cr = std::mem::replace(&mut after_cr, ch == '\r');
            match ch {
                '\n' if was_cr => {}
                '\r' | '\n' => self.newline(),
                '\t' => {
                    for _ in 0..4 {
                        self.insert_char(' ');
                    }
                }
                ch if ch.is_control() => {}
                ch => self.insert_char(ch),
            }
        }
    }

    fn insert_char(&mut self, ch: char) {
        let col = self.col;
        self.line().insert(col, ch);
        self.col += 1;
    }

    fn newline(&mut self) {
        let col = self.col;
        let rest = self.line().split_off(col);
        self.row += 1;
        self.lines.insert(self.row, rest);
        self.col = 0;
    }

    fn backspace(&mut self) {
        if self.col > 0 {
            self.col -= 1;
            let col = self.col;
            self.line().remove(col);
        } else if self.row > 0 {
            let line = self.lines.remove(self.row);
            self.row -= 1;
            self.col = self.lines[self.row].len();
            self.lines[self.row].extend(line);
        }
    }

    fn delete(&mut self) {
        let col = self.col;
        if col < self.lines[self.row].len() {
            self.line().remove(col);
        } else if self.row + 1 < self.lines.len() {
            let next = self.lines.remove(self.row + 1);
            self.line().extend(next);
        }
    }

    fn delete_word(&mut self) {
        while self.col > 0 && self.lines[self.row][self.col - 1] == ' ' {
            self.backspace();
        }
        while self.col > 0 && self.lines[self.row][self.col - 1] != ' ' {
            self.backspace();
        }
    }
}

enum Key {
    Submit,
    Exit,
    Edited,
}

fn apply_key(buffer: &mut Buffer, code: KeyCode, modifiers: KeyModifiers) -> Key {
    let ctrl = modifiers.contains(KeyModifiers::CONTROL);
    match code {
        KeyCode::Char('c') if ctrl => {
            if buffer.is_empty() {
                return Key::Exit;
            }
            *buffer = Buffer::new();
        }
        KeyCode::Char('d') if ctrl => {
            if buffer.is_empty() {
                return Key::Exit;
            }
            buffer.delete();
        }
        KeyCode::Char('a') if ctrl => buffer.col = 0,
        KeyCode::Char('e') if ctrl => buffer.col = buffer.lines[buffer.row].len(),
        KeyCode::Char('u') if ctrl => {
            let col = buffer.col;
            buffer.line().drain(..col);
            buffer.col = 0;
        }
        KeyCode::Char('k') if ctrl => {
            let col = buffer.col;
            buffer.line().truncate(col);
        }
        KeyCode::Char('w') if ctrl => buffer.delete_word(),
        KeyCode::Char('j') if ctrl => buffer.newline(),
        KeyCode::Char(ch) if !ctrl => buffer.insert_char(ch),
        KeyCode::Enter => {
            let line = &buffer.lines[buffer.row];
            if modifiers.contains(KeyModifiers::ALT) {
                buffer.newline();
            } else if buffer.col == line.len() && line.last() == Some(&'\\') {
                buffer.backspace();
                buffer.newline();
            } else {
                return Key::Submit;
            }
        }
        KeyCode::Tab => buffer.insert("    "),
        KeyCode::Backspace => buffer.backspace(),
        KeyCode::Delete => buffer.delete(),
        KeyCode::Left if buffer.col > 0 => buffer.col -= 1,
        KeyCode::Left if buffer.row > 0 => {
            buffer.row -= 1;
            buffer.col = buffer.lines[buffer.row].len();
        }
        KeyCode::Right if buffer.col < buffer.lines[buffer.row].len() => buffer.col += 1,
        KeyCode::Right if buffer.row + 1 < buffer.lines.len() => {
            buffer.row += 1;
            buffer.col = 0;
        }
        KeyCode::Home => buffer.col = 0,
        KeyCode::End => buffer.col = buffer.lines[buffer.row].len(),
        _ => {}
    }
    Key::Edited
}

impl LineEditor {
    /// Reads one message in the shaded input row. Returns `None` on Ctrl+C or
    /// Ctrl+D with an empty row. The input row and hints are erased before
    /// returning, leaving the cursor where they started.
    fn read(&mut self, out: &mut impl Write, display: &Display) -> io::Result<Option<String>> {
        let _raw = RawInput::enter(out)?;
        let mut buffer = Buffer::new();
        let mut history_at = self.history.len();
        let mut draft = String::new();
        let mut above = 0;
        let mut display = Display {
            width: chat_width(terminal_size(true).0),
            ..*display
        };
        // What is on screen: redraw only when the buffer, cursor or width
        // changed, so key releases, focus and mouse events cost nothing.
        let mut drawn: Option<(Buffer, usize)> = None;
        loop {
            if drawn
                .as_ref()
                .is_none_or(|(shown, width)| *shown != buffer || *width != display.width)
            {
                above = draw_input(out, &display, &buffer, above)?;
                drawn = Some((buffer.clone(), display.width));
            }
            match term_event::read()? {
                Event::Resize(cols, _) => {
                    display.width = chat_width(Some(usize::from(cols)));
                    // The terminal may have reflowed the old block: repaint.
                    drawn = None;
                }
                Event::Key(key) if key.kind != KeyEventKind::Release => match key.code {
                    KeyCode::Up if buffer.row == 0 && history_at > 0 => {
                        if history_at == self.history.len() {
                            draft = buffer.text();
                        }
                        history_at -= 1;
                        buffer = Buffer::from_text(&self.history[history_at]);
                    }
                    KeyCode::Down if buffer.row + 1 == buffer.lines.len() && history_at < self.history.len() => {
                        history_at += 1;
                        buffer = Buffer::from_text(if history_at == self.history.len() {
                            &draft
                        } else {
                            &self.history[history_at]
                        });
                    }
                    KeyCode::Up if buffer.row > 0 => {
                        buffer.row -= 1;
                        buffer.col = buffer.col.min(buffer.lines[buffer.row].len());
                    }
                    KeyCode::Down if buffer.row + 1 < buffer.lines.len() => {
                        buffer.row += 1;
                        buffer.col = buffer.col.min(buffer.lines[buffer.row].len());
                    }
                    code => match apply_key(&mut buffer, code, key.modifiers) {
                        Key::Edited => {}
                        Key::Exit => {
                            erase_input(out, &display, above)?;
                            return Ok(None);
                        }
                        Key::Submit => {
                            erase_input(out, &display, above)?;
                            let text = buffer.text();
                            if !text.trim().is_empty() && self.history.last() != Some(&text) {
                                self.history.push(text.clone());
                            }
                            return Ok(Some(text));
                        }
                    },
                },
                Event::Paste(text) => buffer.insert(&text),
                _ => {}
            }
        }
    }
}

/// Draws the input rows, a blank and the hint row, starting at the block's
/// top (`above` rows over the cursor). Returns the new `above`.
fn draw_input(
    out: &mut impl Write,
    display: &Display,
    buffer: &Buffer,
    above: usize,
) -> io::Result<usize> {
    let ink = &display.ink;
    let end = display.end();
    let text_col = MARGIN + 3;
    let room = end.saturating_sub(text_col + 1).max(4);
    if above > 0 {
        write!(out, "\x1b[{above}A")?;
    }
    write!(out, "\r{}\x1b[J", ink.base())?;
    let panel = FG.on(Role::Panel);
    for (i, line) in buffer.lines.iter().enumerate() {
        let glyph = if i == 0 {
            ("❯", ACCENT.on(Role::Panel))
        } else {
            ("·", MUTED.on(Role::Panel))
        };
        let mut row = Row::new()
            .gap(MARGIN)
            .fill(1, Role::Panel)
            .text(glyph.0, glyph.1)
            .fill(1, Role::Panel);
        let cursor = if i == buffer.row { buffer.col } else { line.len() };
        let start = scroll_start(line, cursor, room);
        let mut used = 0;
        let mut before = String::new();
        let mut after = String::new();
        let mut under = None;
        for (j, &ch) in line.iter().enumerate().skip(start) {
            let w = char_width(ch);
            if used + w > room {
                break;
            }
            used += w;
            if j < cursor {
                before.push(ch);
            } else if j == cursor && i == buffer.row {
                under = Some(ch);
            } else {
                after.push(ch);
            }
        }
        row = row.text(before, panel);
        if i == buffer.row {
            let block = Tone::new(Role::Panel).on(Role::Accent);
            row = row.text(under.map_or(" ".to_owned(), String::from), block);
        }
        row = row.text(after, panel);
        if buffer.is_empty() {
            row = row.fill(1, Role::Panel).text("Type a message", MUTED.on(Role::Panel));
        }
        let fill = end.saturating_sub(row.width());
        write!(out, "{}\r\n", row.fill(fill, Role::Panel).line(ink))?;
    }
    write!(out, "{}\r\n", ink.eol())?;
    write!(out, "{}", hint_row(display).line(ink))?;
    let up = buffer.lines.len() + 1 - buffer.row;
    write!(out, "\x1b[{up}A\r")?;
    out.flush()?;
    Ok(buffer.row)
}

/// First visible column of an input line, scrolled horizontally so the text
/// left of `cursor` (plus the cursor block) fits in `room`. One backwards
/// pass from the cursor: the earliest start whose width stays under `room`.
fn scroll_start(line: &[char], cursor: usize, room: usize) -> usize {
    let mut start = cursor;
    let mut used = 0;
    while start > 0 {
        let w = char_width(line[start - 1]);
        if used + w >= room {
            break;
        }
        used += w;
        start -= 1;
    }
    start
}

/// Clears the input block and the blank spacer above it.
fn erase_input(out: &mut impl Write, display: &Display, above: usize) -> io::Result<()> {
    write!(out, "\x1b[{}A\r{}\x1b[J", above + 1, display.ink.base())?;
    out.flush()
}

/// The start screen slides up and away, then the compact header takes its place.
fn collapse_start(
    out: &mut impl Write,
    display: &Display,
    start: &[Row],
    header: &[Row],
) -> io::Result<()> {
    let ink = &display.ink;
    for k in 1..=start.len() {
        let mut frame = format!("\x1b[H{}", ink.base());
        for row in &start[k..] {
            frame.push_str(&row.line(ink));
            frame.push_str("\r\n");
        }
        frame.push_str("\x1b[J");
        write!(out, "{frame}")?;
        out.flush()?;
        thread::sleep(COLLAPSE_FRAME);
    }
    write!(out, "\x1b[H{}\x1b[J", ink.base())?;
    for row in header {
        display.put(out, row.clone())?;
    }
    out.flush()
}

fn clear_screen(out: &mut impl Write, display: &Display) -> io::Result<()> {
    write!(out, "{}\x1b[H\x1b[2J", display.ink.base())
}

#[derive(Clone, Copy)]
enum SpinPhase {
    Prefilling,
    Thinking { started: Instant, tokens: ThoughtTokens },
    Stopped,
}

struct SpinShared {
    phase: SpinPhase,
    turn_start: Instant,
}

struct TurnSpinner {
    shared: Arc<(Mutex<SpinShared>, Condvar)>,
    worker: Option<JoinHandle<()>>,
    ink: Ink,
}

impl TurnSpinner {
    #[cfg(test)]
    fn start(animate: bool, turn_start: Instant) -> Self {
        Self::start_with(animate, turn_start, Ink::plain())
    }

    fn start_with(animate: bool, turn_start: Instant, ink: Ink) -> Self {
        let shared = Arc::new((
            Mutex::new(SpinShared {
                phase: if animate {
                    SpinPhase::Prefilling
                } else {
                    SpinPhase::Stopped
                },
                turn_start,
            }),
            Condvar::new(),
        ));
        if !animate {
            return Self {
                shared,
                worker: None,
                ink,
            };
        }
        let thread_shared = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("bare-chat-spin".into())
            .spawn(move || {
                let (lock, cvar) = &*thread_shared;
                let mut frame_idx = 0_usize;
                let mut guard = lock.lock().unwrap();
                loop {
                    let text = match guard.phase {
                        SpinPhase::Stopped => break,
                        SpinPhase::Prefilling => {
                            format!("prefilling · {:.1}s", guard.turn_start.elapsed().as_secs_f64())
                        }
                        SpinPhase::Thinking { started, tokens } => {
                            format!("thinking · {:.1}s · {tokens}", started.elapsed().as_secs_f64())
                        }
                    };
                    let glyph = theme::SPINNER[frame_idx % theme::SPINNER.len()];
                    let row = bare_label().text(glyph, ACCENT).text(format!(" {text}"), MUTED);
                    let mut stdout = io::stdout();
                    let _ = write!(stdout, "\r{}\x1b[2K{}", ink.base(), row.render(&ink));
                    let _ = stdout.flush();
                    frame_idx = frame_idx.wrapping_add(1);
                    let (next, _) = cvar.wait_timeout(guard, SPINNER_TICK).unwrap();
                    guard = next;
                }
            })
            .ok();
        Self {
            shared,
            worker,
            ink,
        }
    }

    fn set_thinking(&self, started: Instant, tokens: ThoughtTokens) {
        let (lock, cvar) = &*self.shared;
        let mut guard = lock.lock().unwrap();
        if !matches!(guard.phase, SpinPhase::Stopped) {
            let was_prefill = matches!(guard.phase, SpinPhase::Prefilling);
            guard.phase = SpinPhase::Thinking { started, tokens };
            if was_prefill {
                cvar.notify_one();
            }
        }
    }

    fn stop_and_clear(&mut self, out: &mut impl Write) -> io::Result<()> {
        let had_worker = self.worker.is_some();
        {
            let (lock, cvar) = &*self.shared;
            let mut guard = lock.lock().unwrap();
            guard.phase = SpinPhase::Stopped;
            cvar.notify_all();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        if had_worker {
            write!(out, "\r{}\x1b[2K", self.ink.base())?;
            out.flush()?;
        }
        Ok(())
    }
}

impl Drop for TurnSpinner {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.shared;
        if let Ok(mut guard) = lock.lock() {
            guard.phase = SpinPhase::Stopped;
            cvar.notify_all();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

/// Streams text into a column: every line starts with `prefix`, prose is
/// word-wrapped at `width` (when `wrap`), and code passes through untouched.
struct Flow {
    prefix: String,
    prefix_w: usize,
    width: usize,
    wrap: bool,
    tone: Tone,
    ink: Ink,
    col: usize,
    word: String,
    word_w: usize,
    /// Spaces held back until the next word shows whether the line wraps.
    spaces: usize,
}

impl Flow {
    fn new(prefix: String, prefix_w: usize, width: usize, wrap: bool, tone: Tone, ink: Ink) -> Self {
        Self {
            prefix,
            prefix_w,
            width,
            wrap,
            tone,
            ink,
            col: 0,
            word: String::new(),
            word_w: 0,
            spaces: 0,
        }
    }

    fn write_text(&self, out: &mut impl Write, text: &str) -> io::Result<()> {
        if self.tone == FG {
            write!(out, "{text}")
        } else {
            write!(out, "{}", self.ink.paint(text, self.tone))
        }
    }

    fn line_start(&mut self, out: &mut impl Write) -> io::Result<()> {
        if self.col == 0 {
            write!(out, "{}", self.prefix)?;
            self.col = self.prefix_w;
        }
        Ok(())
    }

    fn flush_word(&mut self, out: &mut impl Write) -> io::Result<()> {
        if self.word.is_empty() {
            return Ok(());
        }
        self.line_start(out)?;
        if self.wrap && self.col > self.prefix_w && self.col + self.spaces + self.word_w > self.width {
            writeln!(out)?;
            self.col = 0;
            self.line_start(out)?;
        } else if self.spaces > 0 {
            self.write_text(out, &" ".repeat(self.spaces))?;
            self.col += self.spaces;
        }
        self.spaces = 0;
        let word = std::mem::take(&mut self.word);
        self.write_text(out, &word)?;
        self.col += self.word_w;
        self.word_w = 0;
        Ok(())
    }

    /// One character of prose.
    fn put(&mut self, ch: char, out: &mut impl Write) -> io::Result<()> {
        match ch {
            '\n' => {
                self.flush_word(out)?;
                self.spaces = 0;
                writeln!(out)?;
                self.col = 0;
            }
            ' ' if self.wrap => {
                self.flush_word(out)?;
                self.line_start(out)?;
                self.spaces += 1;
            }
            ch if self.wrap => {
                let w = char_width(ch);
                if self.word_w + w > self.width.saturating_sub(self.prefix_w) {
                    self.flush_word(out)?;
                }
                self.word.push(ch);
                self.word_w += w;
            }
            ch => {
                self.line_start(out)?;
                let mut buf = [0; 4];
                self.write_text(out, ch.encode_utf8(&mut buf))?;
                self.col += char_width(ch);
            }
        }
        Ok(())
    }

    /// One character of a code block: flush left, never wrapped or painted.
    fn code(&mut self, ch: char, out: &mut impl Write) -> io::Result<()> {
        write!(out, "{ch}")?;
        self.col = if ch == '\n' { 0 } else { self.col + char_width(ch) };
        Ok(())
    }

    fn finish(&mut self, out: &mut impl Write) -> io::Result<()> {
        self.flush_word(out)
    }

    /// Ends the current line if anything is on it.
    fn break_line(&mut self, out: &mut impl Write) -> io::Result<()> {
        self.finish(out)?;
        self.spaces = 0;
        if self.col > 0 {
            writeln!(out)?;
            self.col = 0;
        }
        Ok(())
    }
}

struct FenceStream {
    at_line_start: bool,
    in_code_block: bool,
    pending: String,
    flow: Flow,
    rich: bool,
    end: usize,
}

impl FenceStream {
    fn new(display: &Display) -> Self {
        let prefix_w = if display.color { GUTTER } else { 0 };
        Self {
            at_line_start: true,
            in_code_block: false,
            pending: String::new(),
            flow: Flow::new(
                " ".repeat(prefix_w),
                prefix_w,
                display.end(),
                display.color,
                FG,
                display.ink,
            ),
            rich: display.color,
            end: display.end(),
        }
    }

    fn emit(&mut self, ch: char, out: &mut impl Write) -> io::Result<()> {
        if self.in_code_block {
            self.flow.code(ch, out)
        } else {
            self.flow.put(ch, out)
        }
    }

    fn emit_str(&mut self, text: &str, out: &mut impl Write) -> io::Result<()> {
        text.chars().try_for_each(|ch| self.emit(ch, out))
    }

    fn rule(&mut self, lang: &str, out: &mut impl Write) -> io::Result<()> {
        self.flow.break_line(out)?;
        let row = if lang.is_empty() {
            Row::new().text("─".repeat(self.end), RULE)
        } else {
            let head = Row::new().text("── ", RULE).text(lang, MUTED).text(" ", RULE);
            let rest = self.end.saturating_sub(head.width());
            head.text("─".repeat(rest), RULE)
        };
        writeln!(out, "{}", row.render(&self.flow.ink))?;
        self.flow.col = 0;
        Ok(())
    }

    fn push(&mut self, text: &str, out: &mut impl Write) -> io::Result<()> {
        if !self.rich {
            return text.chars().try_for_each(|ch| self.flow.put(ch, out));
        }
        for ch in text.chars() {
            if !self.pending.is_empty() {
                if ch == '\n' {
                    let pending = std::mem::take(&mut self.pending);
                    if let Some(lang) = parse_fence_line(&pending) {
                        self.in_code_block = !self.in_code_block;
                        let lang = if self.in_code_block { lang.to_owned() } else { String::new() };
                        self.rule(&lang, out)?;
                    } else {
                        self.emit_str(&pending, out)?;
                        self.emit('\n', out)?;
                    }
                    self.at_line_start = true;
                } else {
                    self.pending.push(ch);
                    if !could_be_fence_prefix(&self.pending) {
                        let pending = std::mem::take(&mut self.pending);
                        self.emit_str(&pending, out)?;
                        self.at_line_start = false;
                    }
                }
            } else if self.at_line_start {
                if ch == '\n' {
                    self.emit('\n', out)?;
                } else if ch == ' ' || ch == '`' {
                    self.pending.push(ch);
                } else {
                    self.emit(ch, out)?;
                    self.at_line_start = false;
                }
            } else {
                self.emit(ch, out)?;
                if ch == '\n' {
                    self.at_line_start = true;
                }
            }
        }
        Ok(())
    }

    fn finish(&mut self, out: &mut impl Write) -> io::Result<()> {
        if !self.rich {
            return self.flow.finish(out);
        }
        if !self.pending.is_empty() {
            let pending = std::mem::take(&mut self.pending);
            if self.in_code_block && parse_fence_line(&pending).is_some() {
                self.in_code_block = false;
                self.rule("", out)?;
                self.at_line_start = true;
            } else {
                self.emit_str(&pending, out)?;
                self.at_line_start = false;
            }
        }
        if self.in_code_block {
            self.flow.break_line(out)?;
            self.in_code_block = false;
            self.rule("", out)?;
            self.at_line_start = true;
        }
        self.flow.finish(out)
    }
}

fn could_be_fence_prefix(s: &str) -> bool {
    let leading_spaces = s.bytes().take_while(|&b| b == b' ').count();
    if leading_spaces > 3 {
        return false;
    }
    let rest = &s[leading_spaces..];
    if rest.is_empty() {
        return true;
    }
    let ticks = rest.bytes().take_while(|&b| b == b'`').count();
    if ticks == 0 {
        return false;
    }
    let after = &rest[ticks..];
    if ticks < 3 {
        return after.is_empty();
    }
    after.len() <= 32 && !after.contains('`')
}

fn parse_fence_line(s: &str) -> Option<&str> {
    let leading_spaces = s.bytes().take_while(|&b| b == b' ').count();
    if leading_spaces > 3 {
        return None;
    }
    let rest = &s[leading_spaces..];
    let ticks = rest.bytes().take_while(|&b| b == b'`').count();
    if ticks < 3 {
        return None;
    }
    let after = rest[ticks..].trim();
    (!after.contains('`')).then_some(after)
}

fn repl(
    mut transport: Transport,
    mut settings: Settings,
    input: &mut impl BufRead,
    out: &mut impl Write,
    mut display: Display,
) -> io::Result<()> {
    // The start screen stays until the first message, then collapses away.
    let mut start_shown = display.rich();
    let start = start_rows(&transport, &settings, &display);
    if display.rich() {
        clear_screen(out, &display)?;
    }
    for row in &start {
        display.put(out, row.clone())?;
    }
    out.flush()?;
    let mut editor = LineEditor::default();
    let mut history = Vec::new();
    let mut last_thought: Option<LastThought> = None;
    reset_history(&mut history, &settings);
    loop {
        let prompt = if display.rich() {
            transport.finish_turn();
            display.blank(out)?;
            editor.read(out, &display)?
        } else {
            read_prompt(input, out, &display, &mut || transport.finish_turn())?
        };
        let Some(prompt) = prompt else { break };
        if prompt.trim().is_empty() {
            continue;
        }
        if display.rich() && start_shown {
            start_shown = false;
            let header = header_rows(&transport, &settings, &display);
            if display.animate {
                collapse_start(out, &display, &start, &header)?;
            } else {
                clear_screen(out, &display)?;
                for row in &header {
                    display.put(out, row.clone())?;
                }
            }
        }
        if prompt.starts_with('/') && !prompt.contains('\n') {
            if display.rich() {
                display.put(out, Row::new().gap(MARGIN).text(prompt.trim(), MUTED))?;
            }
            let (cmd_name, cmd_arg) = prompt
                .trim()
                .split_once(char::is_whitespace)
                .unwrap_or((prompt.trim(), ""));
            if cmd_name == "/model" {
                if let Transport::Http(ref mut http) = transport {
                    if let Some(notice) = handle_http_model_command(
                        cmd_arg.trim(),
                        http,
                        &mut settings,
                        &display,
                        out,
                    )? {
                        if display.rich() && !start_shown {
                            clear_screen(out, &display)?;
                            for row in header_rows(&transport, &settings, &display) {
                                display.put(out, row)?;
                            }
                        }
                        status_notice(out, &display, &notice)?;
                    }
                    out.flush()?;
                    continue;
                }
            }
            match crate::chat_checkpoints::parse_chat_checkpoint_command(&prompt) {
                Ok(Some(cmd)) => {
                    handle_checkpoint_command(&cmd, &mut transport, &display, out)?;
                    out.flush()?;
                    continue;
                }
                Err(e) => {
                    error_notice(out, &display, &e)?;
                    out.flush()?;
                    continue;
                }
                Ok(None) => {}
            }
            let base = transport.base_model_id().to_owned();
            let models = transport.available_models().to_vec();
            let next = command(
                &prompt,
                &mut settings,
                &mut history,
                last_thought.as_ref(),
                &base,
                &models,
                &mut display,
                out,
            )?;
            match next {
                Next::Exit => break,
                Next::Continue => {}
                Next::Redraw => {
                    // Keep the notice just printed: redraw the header above it.
                    clear_screen(out, &display)?;
                    for row in header_rows(&transport, &settings, &display) {
                        display.put(out, row)?;
                    }
                    let note = match prompt.split_whitespace().next() {
                        Some("/theme") => format!(
                            "Theme {} · saved for future runs",
                            display.ink.palette.name.as_str()
                        ),
                        _ => "Conversation cleared.".to_owned(),
                    };
                    status_notice(out, &display, &note)?;
                }
            }
            transport.set_model(settings.model.as_deref());
            continue;
        }

        if display.rich() {
            for row in you_rows(&prompt, &display) {
                display.put(out, row)?;
            }
            display.blank(out)?;
        } else if display.prompt {
            writeln!(out)?;
        }
        let cancel = CancelToken::default();
        // Esc / Ctrl+C cancel the turn; only a painted terminal is watched,
        // so pipes and tests never touch the TTY.
        let keys = display.rich().then(|| CancelKeys::watch(cancel.clone()));
        let outcome = chat_turn(
            &mut transport,
            &settings,
            &mut history,
            prompt,
            out,
            &display,
            &cancel,
            &mut last_thought,
        );
        drop(keys);
        outcome?;
        if display.rich() {
            display.blank(out)?;
        }
        out.flush()?;
    }
    transport.finish_turn();
    if display.rich() {
        write!(out, "{}", display.ink.reset())?;
    }
    out.flush()
}

/// Sends one user message and streams the reply. On success the exchange is
/// kept in `history`; on failure the user message is popped; on cancel the
/// partial answer is kept, or the unanswered message popped. A completed
/// turn replaces `last_thought` (for `/think`).
#[allow(clippy::too_many_arguments)]
fn chat_turn(
    transport: &mut Transport,
    settings: &Settings,
    history: &mut Vec<Value>,
    prompt: String,
    out: &mut impl Write,
    display: &Display,
    cancel: &CancelToken,
    last_thought: &mut Option<LastThought>,
) -> io::Result<()> {
    history.push(json!({"role":"user","content":prompt}));
    // The spinner writes straight to the terminal: put what is buffered first.
    out.flush()?;
    let start_at = Instant::now();
    let model_badge = transport.active_model_label(settings.model.as_deref());
    let mut spinner = TurnSpinner::start_with(display.animate, start_at, display.ink);
    let mut turn = TurnOutput::new(&model_badge, settings.show_thinking, *display);
    let result = transport.turn(history, settings, cancel, &mut |event| {
        if cancel.is_cancelled() {
            return false;
        }
        match turn.event(event, &mut spinner, out, start_at) {
            Ok(()) => true,
            Err(e) => {
                turn.error = Some(e);
                false
            }
        }
    });
    spinner.stop_and_clear(out)?;
    if let Some(error) = turn.error.take() {
        return Err(error);
    }
    if cancel.is_cancelled() {
        // Collapse (or close) any thinking instead of dumping it in full.
        turn.close_reasoning(&mut spinner, out, start_at)?;
        turn.finish(out, start_at)?;
        if !turn.reasoning.is_empty() {
            *last_thought = Some(LastThought {
                text: turn.reasoning.clone(),
                secs: turn.reasoning_secs(start_at),
                tokens: turn.reasoning_tokens(),
            });
        }
        if turn.content.is_empty() {
            history.pop();
        } else {
            history.push(json!({"role":"assistant","content":turn.content}));
        }
        status_notice(out, display, "Cancelled.")?;
    } else {
        // The final usage count is authoritative over any live count.
        if let Some(exact) = result.as_ref().ok().and_then(|stats| stats.reasoning_tokens) {
            turn.exact_reasoning_tokens = Some(exact);
        }
        turn.finish(out, start_at)?;
        match result {
            Ok(stats) => {
                *last_thought = (!turn.reasoning.is_empty()).then(|| LastThought {
                    text: turn.reasoning.clone(),
                    secs: turn.reasoning_secs(start_at),
                    tokens: turn.reasoning_tokens(),
                });
                let mut assistant = json!({"role":"assistant","content":turn.content});
                if !turn.reasoning.is_empty() {
                    assistant["reasoning_content"] = json!(turn.reasoning);
                }
                history.push(assistant);
                if settings.stats {
                    render_turn_stats(out, &turn, &stats, start_at.elapsed(), display)?;
                }
            }
            Err(e) => {
                history.pop();
                error_notice(out, display, &format!("Turn failed: {}", display_text(&e)))?;
            }
        }
    }
    if display.rich() {
        display.blank(out)?;
    }
    out.flush()
}

/// Cancels one in-flight turn: stops the stream at its next event and, over
/// HTTP, shuts the socket so a read blocked on prefill returns at once.
#[derive(Clone, Default)]
struct CancelToken(Arc<CancelState>);

#[derive(Default)]
struct CancelState {
    cancelled: AtomicBool,
    socket: Mutex<Option<TcpStream>>,
}

impl CancelToken {
    fn cancel(&self) {
        self.0.cancelled.store(true, Ordering::SeqCst);
        if let Some(socket) = self.0.socket.lock().unwrap().take() {
            let _ = socket.shutdown(Shutdown::Both);
        }
    }

    fn is_cancelled(&self) -> bool {
        self.0.cancelled.load(Ordering::SeqCst)
    }

    /// Ties the turn's HTTP socket to this token.
    fn attach(&self, socket: &TcpStream) {
        let Ok(handle) = socket.try_clone() else { return };
        *self.0.socket.lock().unwrap() = Some(handle);
        // A cancel that raced the connect still drops the stream.
        if self.is_cancelled() {
            self.cancel();
        }
    }
}

/// Watches the keyboard during a turn and cancels it on Esc or Ctrl+C. The
/// terminal is put in non-canonical, no-echo, no-signal input mode (output
/// processing stays on, so streamed `\n` still returns the carriage) and
/// restored when this is dropped.
struct CancelKeys {
    done: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
    #[cfg(unix)]
    saved: Option<rustix::termios::Termios>,
}

impl CancelKeys {
    fn watch(cancel: CancelToken) -> Self {
        #[cfg(unix)]
        let saved = Self::keys_mode().ok();
        let done = Arc::new(AtomicBool::new(false));
        let worker_done = Arc::clone(&done);
        let worker = thread::Builder::new()
            .name("bare-chat-keys".into())
            .spawn(move || {
                while !worker_done.load(Ordering::SeqCst) {
                    // Crossterm's tty reader skips buffered events at a zero timeout.
                    match term_event::poll(Duration::from_millis(30)) {
                        Ok(true) => {}
                        Ok(false) => continue,
                        Err(_) => return,
                    }
                    let Ok(event) = term_event::read() else { return };
                    if is_cancel_key(&event) {
                        cancel.cancel();
                        return;
                    }
                }
            })
            .ok();
        Self {
            done,
            worker,
            #[cfg(unix)]
            saved,
        }
    }

    #[cfg(unix)]
    fn keys_mode() -> io::Result<rustix::termios::Termios> {
        use rustix::termios::{tcgetattr, tcsetattr, LocalModes, OptionalActions, SpecialCodeIndex};
        let saved = tcgetattr(io::stdin())?;
        let mut mode = saved.clone();
        mode.local_modes
            .remove(LocalModes::ICANON | LocalModes::ECHO | LocalModes::ISIG | LocalModes::IEXTEN);
        // Return to the poll loop after a partial escape sequence.
        mode.special_codes[SpecialCodeIndex::VMIN] = 0;
        mode.special_codes[SpecialCodeIndex::VTIME] = 0;
        tcsetattr(io::stdin(), OptionalActions::Now, &mode)?;
        Ok(saved)
    }
}

impl Drop for CancelKeys {
    fn drop(&mut self) {
        self.done.store(true, Ordering::SeqCst);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        #[cfg(unix)]
        if let Some(saved) = self.saved.take() {
            use rustix::termios::{tcsetattr, OptionalActions};
            let _ = tcsetattr(io::stdin(), OptionalActions::Now, &saved);
        }
    }
}

fn is_cancel_key(event: &Event) -> bool {
    match event {
        Event::Key(key) if key.kind != KeyEventKind::Release => match key.code {
            KeyCode::Esc => true,
            KeyCode::Char('c') => key.modifiers.contains(KeyModifiers::CONTROL),
            _ => false,
        },
        _ => false,
    }
}

fn render_turn_stats(
    out: &mut impl Write,
    turn: &TurnOutput,
    stats: &GenerateStats,
    elapsed: Duration,
    display: &Display,
) -> io::Result<()> {
    let elapsed_secs = elapsed.as_secs_f64();
    // Prefer the client's true wall-clock stopwatch to first visible token so
    // server queue wait or SSD restore latency is never hidden from TTFT.
    let client_ttft_ms = turn.first_token_ms.or(stats.ttft_ms);
    let queue_ms = match (turn.first_token_ms, stats.ttft_ms) {
        (Some(client_ms), Some(server_ms)) if client_ms - server_ms >= 50.0 => {
            Some(client_ms - server_ms)
        }
        _ => None,
    };
    // The engine's decode rate is authoritative: the client stopwatch only
    // brackets visible chunks, so it misses stripped `<think>`/`</think>` tags
    // and the final EOS step that `completion_tokens` still counts, which
    // inflates tok/s on short replies. Use the stopwatch only for servers
    // that do not report `usage.decode_tok_s`.
    let decode_speed = stats
        .decode_tok_s
        .filter(|v| v.is_finite() && *v > 0.0)
        .or_else(|| match (turn.first_token_ms, turn.last_token_ms) {
            (Some(first_ms), Some(last_ms))
                if stats.completion_tokens > 1 && last_ms > first_ms + 2.0 =>
            {
                Some((stats.completion_tokens - 1) as f64 / ((last_ms - first_ms) * 1e-3))
            }
            _ => None,
        });
    let e2e_speed = stats.completion_tokens as f64 / elapsed_secs.max(f64::EPSILON);
    let primary_speed = match decode_speed {
        Some(dec) if stats.completion_tokens > 1 => format!("{dec:.1} tok/s"),
        _ => format!("{e2e_speed:.1} tok/s"),
    };
    let ttft = match (client_ttft_ms, queue_ms) {
        (Some(ms), Some(q)) => format!("{ms:.0}ms (queued {q:.0}ms)"),
        (Some(ms), None) => format!("{ms:.0}ms"),
        (None, _) => "—".into(),
    };
    let mut rest = format!(
        "{} tok · TTFT {ttft} · {} reused",
        stats.completion_tokens, stats.cached_tokens
    );
    // The percentage divides one accepted path by every tree node, so it understates wide
    // trees. It is only for servers that do not report the per-round mean.
    if let Some(acc) = stats.accepted_per_round {
        if acc.is_finite() && acc >= 0.0 {
            rest.push_str(&format!(" · {acc:.1} acc/round"));
        }
    } else if let Some(accept) = stats.accept_rate_pct.filter(|v| v.is_finite() && *v > 0.0) {
        rest.push_str(&format!(" · {accept:.1}% accept"));
    }
    rest.push_str(&format!(" · {elapsed_secs:.2}s"));
    if turn.model_badge.contains(" · ") {
        if let Some(adapter) = turn.model_badge.rsplit(" · ").next() {
            rest.push_str(&format!(" · {adapter}"));
        }
    }
    display.put(
        out,
        Row::new()
            .gap(GUTTER)
            .text(primary_speed, ACCENT)
            .at(GUTTER + 14)
            .text(
                if display.color {
                    theme::clip(&rest, display.end().saturating_sub(GUTTER + 14))
                } else {
                    rest
                },
                MUTED,
            ),
    )?;
    if let Some(counts) = stats.solospec {
        display.put(out, Row::new().gap(GUTTER).text(qwen35_cli::solospec_label(counts), MUTED))?;
    }
    Ok(())
}

struct TurnOutput {
    model_badge: String,
    show_thinking: bool,
    display: Display,
    content: String,
    reasoning: String,
    /// `reasoning.chars().count()`, kept as chunks arrive.
    reasoning_chars: usize,
    reasoning_chunks: usize,
    /// Exact thinking-block tokens from the backend (live or final usage).
    exact_reasoning_tokens: Option<usize>,
    reasoning_started: Option<Instant>,
    reasoning_ended_ms: Option<f64>,
    thought_header_printed: bool,
    thought_closed: bool,
    /// The `BARE` label has been printed on the turn's first line.
    label_printed: bool,
    content_started: bool,
    fences: FenceStream,
    thought: Flow,
    first_token_ms: Option<f64>,
    last_token_ms: Option<f64>,
    error: Option<io::Error>,
}

impl TurnOutput {
    fn new(model_badge: &str, show_thinking: bool, display: Display) -> Self {
        let indent = if display.color { GUTTER } else { 1 };
        let bar = format!("{}{}", " ".repeat(indent), display.ink.paint("│ ", RULE));
        Self {
            model_badge: model_badge.to_owned(),
            show_thinking,
            display,
            content: String::new(),
            reasoning: String::new(),
            reasoning_chars: 0,
            reasoning_chunks: 0,
            exact_reasoning_tokens: None,
            reasoning_started: None,
            reasoning_ended_ms: None,
            thought_header_printed: false,
            thought_closed: false,
            label_printed: false,
            content_started: false,
            fences: FenceStream::new(&display),
            thought: Flow::new(bar, indent + 2, display.end(), display.color, MUTED, display.ink),
            first_token_ms: None,
            last_token_ms: None,
            error: None,
        }
    }

    /// Starts a new line of the turn: the `BARE` label on the first one,
    /// the gutter on later ones.
    fn open_line(&mut self, out: &mut impl Write) -> io::Result<()> {
        let row = if self.label_printed {
            Row::new().gap(if self.display.color { GUTTER } else { 1 })
        } else {
            self.label_printed = true;
            if self.display.color {
                bare_label()
            } else {
                Row::new().text(" BARE", FG).gap(2)
            }
        };
        write!(out, "{}", row.render(&self.display.ink))
    }

    fn approx_reasoning_tokens(&self) -> usize {
        let by_chars = self.reasoning_chars.div_ceil(4);
        self.reasoning_chunks.max(by_chars)
    }

    /// Exact when the backend reported a count, otherwise a marked estimate.
    fn reasoning_tokens(&self) -> ThoughtTokens {
        match self.exact_reasoning_tokens {
            Some(count) => ThoughtTokens { count, exact: true },
            None => ThoughtTokens { count: self.approx_reasoning_tokens(), exact: false },
        }
    }

    fn reasoning_secs(&self, turn_start: Instant) -> f64 {
        match (self.reasoning_started, self.reasoning_ended_ms) {
            (Some(started), Some(end_ms)) => {
                let start_ms = started.saturating_duration_since(turn_start).as_secs_f64() * 1e3;
                ((end_ms - start_ms) * 1e-3).max(0.0)
            }
            (Some(started), None) => started.elapsed().as_secs_f64(),
            _ => 0.0,
        }
    }

    fn close_thought_block(&mut self, out: &mut impl Write) -> io::Result<()> {
        self.thought.break_line(out)?;
        self.open_line(out)?;
        writeln!(out, "{}", self.display.ink.paint("└─", RULE))?;
        writeln!(out)
    }

    fn close_reasoning(&mut self, spinner: &mut TurnSpinner, out: &mut impl Write, start: Instant) -> io::Result<()> {
        if self.reasoning.is_empty() || self.thought_closed {
            return Ok(());
        }
        self.thought_closed = true;
        spinner.stop_and_clear(out)?;
        if self.show_thinking {
            self.close_thought_block(out)
        } else {
            self.open_line(out)?;
            let row = collapsed_thought_row(self.reasoning_secs(start), self.reasoning_tokens());
            writeln!(out, "{}", row.render(&self.display.ink))
        }
    }

    fn event(
        &mut self,
        event: StreamEvent,
        spinner: &mut TurnSpinner,
        out: &mut impl Write,
        start: Instant,
    ) -> io::Result<()> {
        match event {
            StreamEvent::ReasoningTokens(count) => {
                self.exact_reasoning_tokens = Some(count);
                // The closing `</think>` count can land after the last text.
                if let Some(started) = self.reasoning_started {
                    if !self.show_thinking && !self.thought_closed {
                        spinner.set_thinking(started, self.reasoning_tokens());
                    }
                }
                return Ok(());
            }
            StreamEvent::Reasoning(chunk) if !chunk.is_empty() => {
                let now_ms = start.elapsed().as_secs_f64() * 1e3;
                self.first_token_ms.get_or_insert(now_ms);
                self.last_token_ms = Some(now_ms);
                self.reasoning_ended_ms = Some(now_ms);
                let started = *self.reasoning_started.get_or_insert_with(Instant::now);
                self.reasoning_chunks += 1;
                self.reasoning_chars += chunk.chars().count();
                self.reasoning.push_str(&chunk);
                if self.show_thinking {
                    spinner.stop_and_clear(out)?;
                    if !self.thought_header_printed {
                        self.thought_header_printed = true;
                        self.open_line(out)?;
                        writeln!(out, "{}", self.display.ink.paint("┌─ thinking", MUTED))?;
                    }
                    for ch in display_text(&chunk).chars() {
                        self.thought.put(ch, out)?;
                    }
                    out.flush()?;
                } else {
                    spinner.set_thinking(started, self.reasoning_tokens());
                    return Ok(());
                }
            }
            StreamEvent::Content(chunk) if !chunk.is_empty() => {
                let now_ms = start.elapsed().as_secs_f64() * 1e3;
                self.first_token_ms.get_or_insert(now_ms);
                self.last_token_ms = Some(now_ms);
                spinner.stop_and_clear(out)?;
                if !self.reasoning.is_empty() && !self.thought_closed {
                    self.close_reasoning(spinner, out, start)?;
                }
                if !self.content_started {
                    self.content_started = true;
                    if !self.label_printed {
                        self.open_line(out)?;
                        self.fences.flow.col = if self.display.color { GUTTER } else { 7 };
                    }
                }
                self.content.push_str(&chunk);
                let cleaned = display_text(&chunk);
                self.fences.push(&cleaned, out)?;
                out.flush()?;
            }
            _ => return Ok(()),
        }
        Ok(())
    }

    fn finish(&mut self, out: &mut impl Write, start: Instant) -> io::Result<()> {
        if !self.reasoning.is_empty() && !self.thought_closed {
            self.thought_closed = true;
            if self.show_thinking {
                self.close_thought_block(out)?;
            } else {
                // If no answer content arrived (e.g. max_tokens reached mid-thought or an
                // adapter omitted `</think>`), show the reasoning block directly so the user
                // is never left with an empty turn.
                let thought = LastThought {
                    text: self.reasoning.clone(),
                    secs: self.reasoning_secs(start),
                    tokens: self.reasoning_tokens(),
                };
                let indent = if self.display.color { GUTTER } else { 1 };
                if !self.label_printed && self.display.color {
                    self.label_printed = true;
                    display_label_line(out, &self.display)?;
                }
                render_thought_block(out, &thought, &self.display, indent)?;
            }
        }
        self.fences.finish(out)?;
        if self.fences.flow.col > 0 {
            writeln!(out)?;
            self.fences.flow.col = 0;
        }
        Ok(())
    }
}

/// A line holding only the `BARE` label (a turn that starts with a block).
fn display_label_line(out: &mut impl Write, display: &Display) -> io::Result<()> {
    display.put(out, Row::new().gap(MARGIN).text("BARE", ACCENT_BOLD))
}

#[derive(Debug, PartialEq, Eq)]
struct Endpoint {
    host: String,
    port: u16,
    authority: String,
}

impl Endpoint {
    fn parse(url: &str) -> Result<Self, String> {
        let invalid = || {
            "expected an HTTP URL such as http://127.0.0.1:8080 or http://[::1]:8080/v1".to_owned()
        };
        let rest = url.strip_prefix("http://").ok_or_else(invalid)?;
        let (authority, path) = rest.split_once('/').unwrap_or((rest, ""));
        if !matches!(path, "" | "v1" | "v1/") {
            return Err(invalid());
        }
        let (host, port) = if let Some(v6) = authority.strip_prefix('[') {
            let (host, port) = v6.split_once(']').ok_or_else(invalid)?;
            host.parse::<Ipv6Addr>().map_err(|_| invalid())?;
            let port = if port.is_empty() {
                None
            } else {
                Some(port.strip_prefix(':').ok_or_else(invalid)?)
            };
            (host, port)
        } else {
            let (host, port) = authority
                .split_once(':')
                .map_or((authority, None), |(host, port)| (host, Some(port)));
            if host.is_empty()
                || !host
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'-' | b'_'))
            {
                return Err(invalid());
            }
            (host, port)
        };
        let port = match port {
            Some(port) => port
                .parse::<u16>()
                .ok()
                .filter(|&n| n > 0)
                .ok_or_else(invalid)?,
            None => 80,
        };
        Ok(Self {
            host: host.to_owned(),
            port,
            authority: authority.to_owned(),
        })
    }

    fn url(&self) -> String {
        format!("http://{}", self.authority)
    }

    fn socket(&self, read_timeout: Duration, write_timeout: Duration) -> io::Result<TcpStream> {
        let addresses = (self.host.as_str(), self.port).to_socket_addrs()?;
        let mut error = io::Error::new(io::ErrorKind::AddrNotAvailable, "host has no addresses");
        for addr in addresses {
            match TcpStream::connect_timeout(&addr, read_timeout.min(Duration::from_secs(3))) {
                Ok(socket) => {
                    // Small request and SSE writes: no Nagle delay.
                    let _ = socket.set_nodelay(true);
                    socket.set_read_timeout(Some(read_timeout))?;
                    socket.set_write_timeout(Some(write_timeout))?;
                    return Ok(socket);
                }
                Err(e) => error = e,
            }
        }
        Err(error)
    }
}

pub(crate) struct HttpConnection {
    endpoint: Endpoint,
    api_key: Option<String>,
    read_timeout: Duration,
    write_timeout: Duration,
}

impl HttpConnection {
    pub(crate) fn new(
        url: &str,
        api_key: Option<String>,
        read_timeout: Duration,
        write_timeout: Duration,
    ) -> Result<Self, String> {
        if api_key
            .as_ref()
            .is_some_and(|key| key.bytes().any(|c| c.is_ascii_control()))
        {
            return Err("API key contains an invalid HTTP header character".into());
        }
        Ok(Self {
            endpoint: Endpoint::parse(url)?,
            api_key: api_key.filter(|key| !key.is_empty()),
            read_timeout,
            write_timeout,
        })
    }

    pub(crate) fn authority(&self) -> &str {
        &self.endpoint.authority
    }

    pub(crate) fn host(&self) -> &str {
        &self.endpoint.host
    }

    pub(crate) fn port(&self) -> u16 {
        self.endpoint.port
    }

    pub(crate) fn get_json(&self, path: &str) -> Result<Value, String> {
        self.request("GET", path, None)?.json()
    }

    fn request(&self, method: &str, path: &str, json: Option<&Value>) -> Result<Body, String> {
        self.request_with(method, path, json, None)
    }

    /// `request`, with the socket tied to `cancel` from the moment it
    /// connects, so a cancel also unblocks the wait for response headers.
    fn request_with(
        &self,
        method: &str,
        path: &str,
        json: Option<&Value>,
        cancel: Option<&CancelToken>,
    ) -> Result<Body, String> {
        let mut socket = self
            .endpoint
            .socket(self.read_timeout, self.write_timeout)
            .map_err(|e| e.to_string())?;
        if let Some(cancel) = cancel {
            cancel.attach(&socket);
        }
        let body = json.map(Value::to_string);
        let write = (|| -> io::Result<()> {
            write!(
                socket,
                "{method} {path} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n",
                self.endpoint.authority
            )?;
            if let Some(key) = &self.api_key {
                write!(socket, "Authorization: Bearer {key}\r\n")?;
            }
            if let Some(body) = &body {
                write!(socket, "Content-Type: application/json\r\nAccept: text/event-stream\r\nContent-Length: {}\r\n\r\n{body}", body.len())?;
            } else {
                write!(socket, "Accept: application/json\r\n\r\n")?;
            }
            socket.flush()
        })();
        write.map_err(|e| e.to_string())?;

        let mut reader = BufReader::new(socket);
        let mut line = String::new();
        bounded_line(&mut reader, &mut line).map_err(|e| e.to_string())?;
        let mut status_line = line.split_whitespace();
        let version = status_line.next();
        let status: u16 = status_line
            .next()
            .and_then(|code| code.parse().ok())
            .filter(|_| matches!(version, Some("HTTP/1.0" | "HTTP/1.1")))
            .ok_or("invalid HTTP status line")?;
        let mut length = None;
        let mut chunked = false;
        let mut total_header_bytes = line.len();
        loop {
            let n = bounded_line(&mut reader, &mut line).map_err(|e| e.to_string())?;
            total_header_bytes += n;
            if n == 0 || total_header_bytes > 64 * 1024 {
                return Err("truncated or oversized HTTP response headers".into());
            }
            let header = line.trim_end_matches(['\r', '\n']);
            if header.is_empty() {
                break;
            }
            let (name, value) = header
                .split_once(':')
                .ok_or("invalid HTTP response header")?;
            if name.eq_ignore_ascii_case("content-length") {
                let n = value
                    .trim()
                    .parse()
                    .map_err(|_| "invalid HTTP content length")?;
                if length.replace(n).is_some_and(|previous| previous != n) {
                    return Err("conflicting HTTP content lengths".into());
                }
            } else if name.eq_ignore_ascii_case("transfer-encoding") {
                if !value.trim().eq_ignore_ascii_case("chunked") || chunked {
                    return Err("unsupported HTTP transfer encoding".into());
                }
                chunked = true;
            }
        }
        let framing = if chunked {
            Framing::Chunked {
                remaining: 0,
                need_crlf: false,
                done: false,
            }
        } else if let Some(n) = length {
            Framing::Length(n)
        } else {
            Framing::Close
        };
        let mut body = Body { reader, framing };
        if !(200..300).contains(&status) {
            let details = body.json().ok();
            let details = details.as_ref().and_then(|v| error_message(&v["error"]));
            return Err(details.map_or_else(
                || format!("HTTP {status}"),
                |message| format!("HTTP {status}: {message}"),
            ));
        }
        Ok(body)
    }

    pub(crate) fn endpoint_url(&self) -> String {
        self.endpoint.url()
    }

    pub(crate) fn post(&self, path: &str, json: &Value) -> Result<Body, String> {
        self.request("POST", path, Some(json))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ServedModel {
    url: String,
    authority: String,
    id: String,
    is_base: bool,
}

enum ModelTarget<'a> {
    Switch(&'a ServedModel),
    ConnectUrl(String),
    SameServer(String),
    Ambiguous(Vec<&'a ServedModel>),
    OutOfRange(usize),
}

pub(crate) fn is_loopback_host(host: &str) -> bool {
    matches!(host, "127.0.0.1" | "localhost" | "::1" | "[::1]")
}

fn probe_models_at(
    url: &str,
    api_key: Option<&str>,
    timeout: Duration,
) -> Result<Vec<ServedModel>, String> {
    let conn = HttpConnection::new(url, api_key.map(str::to_owned), timeout, timeout)?;
    let response = conn.get_json("/v1/models")?;
    let endpoint_url = conn.endpoint.url();
    let authority = conn.endpoint.authority;
    let models = response["data"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .enumerate()
                .filter_map(|(i, item)| {
                    item["id"]
                        .as_str()
                        .filter(|id| !id.is_empty())
                        .map(|id| ServedModel {
                            url: endpoint_url.clone(),
                            authority: authority.clone(),
                            id: id.to_owned(),
                            is_base: i == 0,
                        })
                })
                .collect()
        })
        .unwrap_or_default();
    Ok(models)
}

/// Probes every URL at once, so the slowest probe bounds the wait instead
/// of their sum. Results keep the order of `urls`; failures are `None`.
fn probe_models_parallel(
    urls: &[String],
    api_key: Option<&str>,
    timeout: Duration,
) -> Vec<Option<Vec<ServedModel>>> {
    thread::scope(|scope| {
        let probes: Vec<_> = urls
            .iter()
            .map(|url| scope.spawn(move || probe_models_at(url, api_key, timeout).ok()))
            .collect();
        probes
            .into_iter()
            .map(|probe| probe.join().ok().flatten())
            .collect()
    })
}

fn discover_served_models(http: &HttpClient) -> Vec<ServedModel> {
    const PROBE_TIMEOUT: Duration = Duration::from_millis(100);
    let api_key = http.connection.api_key.as_deref();
    let current_url = http.connection.endpoint.url();
    let mut urls = vec![current_url.clone()];
    if is_loopback_host(&http.connection.endpoint.host) {
        let current_port = http.connection.endpoint.port;
        urls.extend(
            (8080..=8089)
                .filter(|&port| port != current_port)
                .map(|port| format!("http://127.0.0.1:{port}")),
        );
    }
    let mut probes = probe_models_parallel(&urls, api_key, PROBE_TIMEOUT).into_iter();
    let mut out = match probes.next().flatten() {
        Some(models) if !models.is_empty() => models,
        _ => http
            .available_models
            .iter()
            .enumerate()
            .map(|(i, id)| ServedModel {
                url: current_url.clone(),
                authority: http.connection.endpoint.authority.clone(),
                id: id.clone(),
                is_base: i == 0,
            })
            .collect(),
    };
    out.extend(probes.flatten().flatten());
    out
}

fn resolve_served_model<'a>(
    arg: &str,
    current_url: &str,
    current_base: &str,
    served: &'a [ServedModel],
) -> ModelTarget<'a> {
    if arg.starts_with("http://") || arg.starts_with("https://") {
        return ModelTarget::ConnectUrl(arg.to_owned());
    }
    if let Some(port_str) = arg.strip_prefix(':') {
        if port_str.parse::<u16>().is_ok_and(|p| p > 0) {
            return ModelTarget::ConnectUrl(format!("http://127.0.0.1{arg}"));
        }
    }
    if arg == "base" {
        return ModelTarget::SameServer(current_base.to_owned());
    }
    if !arg.is_empty() && arg.chars().all(|c| c.is_ascii_digit()) {
        if let Ok(idx) = arg.parse::<usize>() {
            if idx >= 1 && idx <= served.len() {
                return ModelTarget::Switch(&served[idx - 1]);
            }
            if !served.is_empty() {
                return ModelTarget::OutOfRange(served.len());
            }
        }
    }
    let exact: Vec<&ServedModel> = served.iter().filter(|m| m.id == arg).collect();
    if let Some(m) = exact.iter().find(|m| m.url == current_url) {
        return ModelTarget::Switch(m);
    }
    if exact.len() == 1 {
        return ModelTarget::Switch(exact[0]);
    }
    if exact.len() > 1 {
        return ModelTarget::Ambiguous(exact);
    }
    let arg_lower = arg.to_ascii_lowercase();
    let short_matches: Vec<&ServedModel> = served
        .iter()
        .filter(|m| short_model_name(&m.id).eq_ignore_ascii_case(arg))
        .collect();
    if let Some(m) = short_matches.iter().find(|m| m.url == current_url) {
        return ModelTarget::Switch(m);
    }
    if short_matches.len() == 1 {
        return ModelTarget::Switch(short_matches[0]);
    }
    if short_matches.len() > 1 {
        return ModelTarget::Ambiguous(short_matches);
    }
    let sub_matches: Vec<&ServedModel> = served
        .iter()
        .filter(|m| m.id.to_ascii_lowercase().contains(&arg_lower))
        .collect();
    if sub_matches.len() == 1 {
        return ModelTarget::Switch(sub_matches[0]);
    }
    if sub_matches.len() > 1 {
        return ModelTarget::Ambiguous(sub_matches);
    }
    ModelTarget::SameServer(arg.to_owned())
}

fn handle_checkpoint_command(
    cmd: &crate::chat_checkpoints::ChatCheckpointCmd,
    transport: &mut Transport,
    display: &Display,
    out: &mut impl Write,
) -> io::Result<()> {
    use crate::chat_checkpoints::{
        format_checkpoint_list, format_restore_response, format_save_response,
        format_unpin_response, format_verify_response, ChatCheckpointCmd,
    };
    use crate::checkpoint_http::CheckpointHttpClient;
    use bare_server::checkpoints::{RestoreCheckpointRequest, SaveCheckpointRequest};

    let message: Result<String, String> = match transport {
        Transport::Http(http) => CheckpointHttpClient::new(
            &http.connection.endpoint.url(),
            http.connection.api_key.clone(),
        )
        .and_then(|client| match cmd {
            ChatCheckpointCmd::Save { tag, tier, pin } => client
                .save(&SaveCheckpointRequest { tag: tag.clone(), tier: *tier, pin: *pin })
                .map(|resp| format_save_response(&resp))
                .map_err(|e| e.to_string()),
            ChatCheckpointCmd::Load { selector, min_tier, allow_context_fallback } => client
                .restore(&RestoreCheckpointRequest {
                    selector: selector.clone(),
                    min_tier: *min_tier,
                    allow_context_fallback: *allow_context_fallback,
                })
                .map(|resp| format_restore_response(&resp))
                .map_err(|e| e.to_string()),
            ChatCheckpointCmd::List => client
                .list()
                .map(|items| format_checkpoint_list(&items))
                .map_err(|e| e.to_string()),
            ChatCheckpointCmd::Verify { selector } => client
                .verify(selector)
                .map(|resp| format_verify_response(&resp))
                .map_err(|e| e.to_string()),
            ChatCheckpointCmd::Unpin { selector } => client
                .unpin(selector)
                .map(|unpinned| format_unpin_response(selector, unpinned))
                .map_err(|e| e.to_string()),
        }),
        Transport::Direct { backend, .. } => match cmd {
            ChatCheckpointCmd::Save { tag, tier, pin } => backend
                .save_checkpoint(&SaveCheckpointRequest {
                    tag: tag.clone(),
                    tier: *tier,
                    pin: *pin,
                })
                .map(|resp| format_save_response(&resp))
                .map_err(|e| e.to_string()),
            ChatCheckpointCmd::Load { selector, min_tier, allow_context_fallback } => backend
                .restore_checkpoint(&RestoreCheckpointRequest {
                    selector: selector.clone(),
                    min_tier: *min_tier,
                    allow_context_fallback: *allow_context_fallback,
                })
                .map(|resp| format_restore_response(&resp))
                .map_err(|e| e.to_string()),
            ChatCheckpointCmd::List => backend
                .list_checkpoints()
                .map(|items| format_checkpoint_list(&items))
                .map_err(|e| e.to_string()),
            ChatCheckpointCmd::Verify { selector } => backend
                .verify_checkpoint(selector)
                .map(|resp| format_verify_response(&resp))
                .map_err(|e| e.to_string()),
            ChatCheckpointCmd::Unpin { selector } => backend
                .unpin_checkpoint(selector)
                .map(|()| format_unpin_response(selector, true))
                .map_err(|e| e.to_string()),
        },
    };
    match message {
        Ok(text) => {
            for line in text.lines() {
                status_notice(out, display, line)?;
            }
        }
        Err(err) => error_notice(out, display, &err)?,
    }
    Ok(())
}

fn handle_http_model_command(
    arg: &str,
    http: &mut HttpClient,
    settings: &mut Settings,
    display: &Display,
    out: &mut impl Write,
) -> io::Result<Option<String>> {
    if arg.is_empty() {
        http.discovered_models = discover_served_models(http);
        let current_url = http.connection.endpoint.url();
        let active_effective = match settings.model.as_deref() {
            Some(m) if !m.is_empty() && m != "base" => m,
            _ => http.model.as_str(),
        };
        if http.discovered_models.is_empty() {
            status_notice(
                out,
                display,
                &format!(
                    "Active model {} ({})",
                    short_model_name(active_effective),
                    display_text(&http.connection.endpoint.authority)
                ),
            )?;
            return Ok(None);
        }
        let rows: Vec<(String, String)> = http
            .discovered_models
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let mark = if m.url == current_url && m.id == active_effective {
                    "●"
                } else {
                    "○"
                };
                let role = if m.is_base { "base" } else { "LoRA" };
                (
                    format!("{}. {mark} {}", i + 1, short_model_name(&m.id)),
                    format!("{role} · {}", display_text(&m.authority)),
                )
            })
            .collect();
        let title = format!(
            "MODELS AND SERVERS · Active {} ({})",
            short_model_name(active_effective),
            display_text(&http.connection.endpoint.authority)
        );
        render_columns(out, display, (title.as_str(), &rows[..]), None)?;
        status_notice(out, display, "Use /model <number|name|url> to switch.")?;
        return Ok(None);
    }

    if http.discovered_models.is_empty() || !arg.chars().all(|c| c.is_ascii_digit()) {
        http.discovered_models = discover_served_models(http);
    }
    let current_url = http.connection.endpoint.url();
    let current_base = http.base_model.clone();
    let served = http.discovered_models.clone();
    match resolve_served_model(arg, &current_url, &current_base, &served) {
        ModelTarget::Switch(target) => {
            if target.url != current_url {
                match HttpClient::connect(
                    &target.url,
                    http.connection.api_key.clone(),
                    Some(target.id.clone()),
                ) {
                    Ok(mut next_http) => {
                        next_http.discovered_models = served.clone();
                        *http = next_http;
                        settings.model = Some(target.id.clone());
                        Ok(Some(format!(
                            "Switched to {} ({})",
                            short_model_name(&target.id),
                            display_text(&target.authority)
                        )))
                    }
                    Err(e) => {
                        error_notice(out, display, &format!("Could not switch to {}: {e}", target.url))?;
                        Ok(None)
                    }
                }
            } else {
                http.model = target.id.clone();
                settings.model = Some(target.id.clone());
                Ok(Some(format!(
                    "Switched to {} ({})",
                    short_model_name(&target.id),
                    display_text(&target.authority)
                )))
            }
        }
        ModelTarget::ConnectUrl(url) => {
            match HttpClient::connect(&url, http.connection.api_key.clone(), None) {
                Ok(mut next_http) => {
                    next_http.discovered_models = discover_served_models(&next_http);
                    let notice = format!(
                        "Switched to {} ({})",
                        short_model_name(&next_http.model),
                        display_text(&next_http.connection.endpoint.authority)
                    );
                    settings.model = Some(next_http.model.clone());
                    *http = next_http;
                    Ok(Some(notice))
                }
                Err(e) => {
                    error_notice(out, display, &format!("Could not connect to {url}: {e}"))?;
                    Ok(None)
                }
            }
        }
        ModelTarget::SameServer(id) => {
            settings.model = Some(id.clone());
            http.model = id.clone();
            Ok(Some(format!(
                "Switched to {} ({})",
                short_model_name(&id),
                display_text(&http.connection.endpoint.authority)
            )))
        }
        ModelTarget::Ambiguous(matches) => {
            let options: Vec<String> = matches
                .iter()
                .map(|m| format!("{} ({})", short_model_name(&m.id), m.authority))
                .collect();
            error_notice(
                out,
                display,
                &format!(
                    "Ambiguous model '{arg}': matches {}. Use number or full URL.",
                    options.join(", ")
                ),
            )?;
            Ok(None)
        }
        ModelTarget::OutOfRange(max) => {
            error_notice(
                out,
                display,
                &format!("Model index {arg} out of range (1..={max})."),
            )?;
            Ok(None)
        }
    }
}

struct HttpClient {
    connection: HttpConnection,
    default_effort: Option<f32>,
    base_model: String,
    model: String,
    available_models: Vec<String>,
    discovered_models: Vec<ServedModel>,
}

impl HttpClient {
    fn connect(url: &str, api_key: Option<String>, model: Option<String>) -> Result<Self, String> {
        let connection = HttpConnection::new(
            url,
            api_key,
            Duration::from_secs(120),
            Duration::from_secs(15),
        )?;
        let mut response = connection.request("GET", "/v1/models", None).map_err(|e| {
            format!("Could not connect to {} ({e}). Start bare serve <model> or run bare chat <model_dir_or_hf_repo> directly.", connection.endpoint.url())
        })?;
        let response = response.json()?;
        let available_models: Vec<String> = response["data"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|item| {
                        item["id"]
                            .as_str()
                            .filter(|id| !id.is_empty())
                            .map(str::to_owned)
                    })
                    .collect()
            })
            .unwrap_or_default();
        let discovered = available_models.first().cloned();
        let active = model
            .or_else(|| discovered.clone())
            .filter(|id| !id.is_empty())
            .ok_or("no model ID found at /v1/models; specify --model <id>")?;
        let base_model = discovered.unwrap_or_else(|| active.clone());
        Ok(Self {
            connection,
            default_effort: response["default_reasoning_effort"].as_f64().map(|n| n as f32),
            base_model,
            model: active,
            available_models,
            discovered_models: Vec::new(),
        })
    }

    fn turn(
        &self,
        history: &[Value],
        settings: &Settings,
        cancel: &CancelToken,
        event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        // Avoid widening 0.99f32 past the server's 0.99 upper bound.
        let effort = match settings.effort {
            0.0 => json!("none"),
            0.1 => json!("minimal"),
            0.2 => json!("low"),
            0.7 => json!("medium"),
            0.9 => json!("high"),
            0.99 => json!("xhigh"),
            other => json!(other),
        };
        let request = json!({
            "model":self.model, "messages":history, "stream":true,
            "stream_options":{"include_usage":true},
            "temperature":settings.temperature, "top_p":settings.top_p,
            "reasoning_effort":effort, "max_tokens":settings.max_tokens,
        });
        let mut body = self.connection.request_with(
            "POST",
            "/v1/chat/completions",
            Some(&request),
            Some(cancel),
        )?;
        // `Body` buffers its socket itself: no second `BufReader` on top.
        parse_sse(&mut body, event)
    }
}

fn error_message(error: &Value) -> Option<&str> {
    error.as_str().or_else(|| error["message"].as_str())
}

fn bounded_line(reader: &mut impl BufRead, line: &mut String) -> io::Result<usize> {
    const LIMIT: usize = 1024 * 1024;
    line.clear();
    let n = reader.take((LIMIT + 1) as u64).read_line(line)?;
    if n > LIMIT {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "oversized HTTP line",
        ));
    }
    Ok(n)
}

pub(crate) struct Body {
    reader: BufReader<TcpStream>,
    framing: Framing,
}

enum Framing {
    Close,
    Length(u64),
    Chunked {
        remaining: u64,
        need_crlf: bool,
        done: bool,
    },
}

impl Body {
    fn json(&mut self) -> Result<Value, String> {
        const LIMIT: u64 = 1024 * 1024;
        let mut bytes = Vec::new();
        self.take(LIMIT + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| e.to_string())?;
        if bytes.len() as u64 > LIMIT {
            return Err("oversized HTTP JSON response".into());
        }
        serde_json::from_slice(&bytes).map_err(|e| format!("invalid HTTP JSON response: {e}"))
    }
}

impl Body {
    /// Bytes left in the current frame (reading the next chunk header when
    /// one is due); `None` when the body runs until the server closes.
    fn frame_left(&mut self) -> io::Result<Option<u64>> {
        match &mut self.framing {
            Framing::Close => Ok(None),
            Framing::Length(remaining) => Ok(Some(*remaining)),
            Framing::Chunked {
                remaining,
                need_crlf,
                done,
            } => {
                if *done {
                    return Ok(Some(0));
                }
                if *remaining == 0 {
                    if *need_crlf {
                        let mut delimiter = [0; 2];
                        self.reader.read_exact(&mut delimiter)?;
                        if delimiter != *b"\r\n" {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "invalid HTTP chunk delimiter",
                            ));
                        }
                    }
                    let mut line = String::new();
                    bounded_line(&mut self.reader, &mut line)?;
                    let size = line.split(';').next().unwrap_or("").trim();
                    *remaining = u64::from_str_radix(size, 16).map_err(|_| {
                        io::Error::new(io::ErrorKind::InvalidData, "invalid HTTP chunk length")
                    })?;
                    if *remaining == 0 {
                        *done = true;
                        return Ok(Some(0));
                    }
                    *need_crlf = true;
                }
                Ok(Some(*remaining))
            }
        }
    }
}

/// The body is read through the socket's own buffer, framed: `fill_buf`
/// never hands out bytes past the current chunk or `Content-Length`.
impl BufRead for Body {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        let left = self.frame_left()?;
        if left == Some(0) {
            return Ok(&[]);
        }
        let bytes = self.reader.fill_buf()?;
        let Some(left) = left else { return Ok(bytes) };
        if bytes.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated HTTP response body",
            ));
        }
        let n = bytes.len().min(usize::try_from(left).unwrap_or(usize::MAX));
        Ok(&bytes[..n])
    }

    fn consume(&mut self, amount: usize) {
        match &mut self.framing {
            Framing::Close => {}
            Framing::Length(remaining) | Framing::Chunked { remaining, .. } => {
                *remaining -= amount as u64;
            }
        }
        self.reader.consume(amount);
    }
}

impl Read for Body {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        if bytes.is_empty() {
            return Ok(0);
        }
        let available = self.fill_buf()?;
        let n = available.len().min(bytes.len());
        bytes[..n].copy_from_slice(&available[..n]);
        self.consume(n);
        Ok(n)
    }
}

pub(crate) fn next_sse_payload(
    reader: &mut impl BufRead,
    line: &mut String,
    data: &mut String,
) -> Result<Option<Value>, String> {
    loop {
        if bounded_line(reader, line).map_err(|e| e.to_string())? == 0 {
            return Err("stream closed before [DONE]".into());
        }
        let trimmed = line.trim_end_matches(['\r', '\n']).to_owned();
        if let Some(value) = trimmed.strip_prefix("data:") {
            if !data.is_empty() {
                data.push('\n');
            }
            data.push_str(value.strip_prefix(' ').unwrap_or(value));
            if data.len() > 1024 * 1024 {
                return Err("oversized SSE frame".into());
            }
            continue;
        }
        if !trimmed.is_empty() || data.is_empty() {
            continue;
        }
        let frame = std::mem::take(data);
        if frame.trim() == "[DONE]" {
            return Ok(None);
        }
        let payload: Value =
            serde_json::from_str(&frame).map_err(|e| format!("invalid SSE data: {e}"))?;
        if !payload["error"].is_null() {
            return Err(error_message(&payload["error"])
                .unwrap_or("server returned an SSE error")
                .to_owned());
        }
        return Ok(Some(payload));
    }
}

fn parse_sse(
    reader: &mut impl BufRead,
    event: &mut dyn FnMut(StreamEvent) -> bool,
) -> Result<GenerateStats, String> {
    let mut stats = GenerateStats::default();
    let mut line = String::new();
    let mut data = String::new();
    loop {
        match next_sse_payload(reader, &mut line, &mut data)? {
            None => return Ok(stats),
            Some(payload) => {
                if !apply_sse_payload(&payload, &mut stats, event) {
                    return Ok(stats);
                }
            }
        }
    }
}

fn apply_sse_payload(
    payload: &Value,
    stats: &mut GenerateStats,
    event: &mut dyn FnMut(StreamEvent) -> bool,
) -> bool {
    let choice = &payload["choices"][0];
    let delta = &choice["delta"];
    // bare serve's running thinking-token count precedes the text it covers.
    if let Some(count) = delta["reasoning_tokens"].as_u64() {
        if !event(StreamEvent::ReasoningTokens(count as usize)) {
            return false;
        }
    }
    if let Some(reasoning) = delta["reasoning_content"].as_str() {
        if !event(StreamEvent::Reasoning(reasoning.to_owned())) {
            return false;
        }
    }
    if let Some(content) = delta["content"].as_str() {
        if !event(StreamEvent::Content(content.to_owned())) {
            return false;
        }
    }
    if let Some(reason) = choice["finish_reason"].as_str() {
        stats.finish_reason = reason.to_owned();
    }
    let usage = &payload["usage"];
    if let Some(counts) = usage.get("solospec") {
        stats.solospec = serde_json::from_value(counts.clone()).ok();
    }
    if let Some(count) = usage["prompt_tokens"].as_u64() {
        stats.prompt_tokens = count as usize;
    }
    if let Some(count) = usage["completion_tokens"].as_u64() {
        stats.completion_tokens = count as usize;
    }
    if let Some(count) = usage["prompt_tokens_details"]["cached_tokens"].as_u64() {
        stats.cached_tokens = count as usize;
    }
    if let Some(dps) = usage["decode_tok_s"].as_f64() {
        stats.decode_tok_s = Some(dps);
    }
    if let Some(ttft) = usage["ttft_ms"].as_f64() {
        stats.ttft_ms = Some(ttft);
    }
    if let Some(accept) = usage["accept_rate_pct"].as_f64() {
        stats.accept_rate_pct = Some(accept);
    }
    if let Some(mean_k) = usage["mean_k"].as_f64() {
        stats.mean_k = Some(mean_k);
    }
    if let Some(acc) = usage["accepted_per_round"].as_f64() {
        stats.accepted_per_round = Some(acc);
    }
    if let Some(count) = usage["completion_tokens_details"]["reasoning_tokens"].as_u64() {
        stats.reasoning_tokens = Some(count as usize);
    }
    true
}

#[cfg(test)]
mod tests {

    fn strip_ansi(text: &str) -> String {
        let mut out = String::new();
        let mut chars = text.chars();
        while let Some(ch) = chars.next() {
            if ch == '\x1b' {
                for c in chars.by_ref() {
                    if c.is_ascii_alphabetic() {
                        break;
                    }
                }
            } else {
                out.push(ch);
            }
        }
        out
    }

    fn fixture_http(base: &str) -> Transport {
        Transport::Http(HttpClient {
            default_effort: None,
            connection: HttpConnection::new(
                "http://127.0.0.1:8080",
                None,
                Duration::from_secs(1),
                Duration::from_secs(1),
            )
            .unwrap(),
            base_model: base.into(),
            model: base.into(),
            available_models: Vec::new(),
            discovered_models: Vec::new(),
        })
    }

    fn screen(rows: &[Row]) -> String {
        rows.iter().map(Row::plain).collect::<Vec<_>>().join("\n")
    }

    #[test]
    fn help_lists_vmm_engine_flags() {
        for flag in ["--vmm-kv", "--no-vmm-kv", "--vmm-shrink"] {
            assert!(HELP.contains(flag), "chat HELP missing {flag}");
        }
    }

    #[test]
    fn dark_start_screen_matches_the_mockup_layout() {
        let display = Display {
            color: true,
            prompt: true,
            width: 96,
            height: 40,
            ink: Ink::test(ThemeName::Dark),
            ..Display::default()
        };
        let rows = start_rows(&fixture_http("/home/u/Qwen4-35B-A3B"), &Settings::default(), &display);
        let text = screen(&rows);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[3], format!("    {}{}model    Qwen4-35B-A3B", theme::WORDMARK[0], " ".repeat(20)));
        assert!(lines[5].ends_with("server   127.0.0.1:8080"), "{text}");
        assert!(lines[7].contains("   / CHAT") && lines[7].ends_with("status   ● connected"), "{text}");
        assert!(text.contains("    effort off   ·   temp 0   ·   max 2048"), "{text}");
        assert!(text.contains("Run it bare."), "{text}");
        assert!(rows.iter().all(|row| row.width() <= 93), "{text}");
    }

    #[test]
    fn light_start_screen_uses_the_pixel_logo() {
        let display = Display {
            color: true,
            prompt: true,
            width: 96,
            height: 40,
            ink: Ink::test(ThemeName::Light),
            ..Display::default()
        };
        let text = screen(&start_rows(&fixture_http("Qwen4-35B-A3B"), &Settings::default(), &display));
        let lines: Vec<&str> = text.lines().collect();
        assert!(lines[3].contains("B A R E   /   C H A T") && lines[3].ends_with("● connected"), "{text}");
        assert!(lines[7].ends_with("Model          Qwen4-35B-A3B"), "{text}");
        assert!(lines[9].ends_with("Endpoint       http://127.0.0.1:8080"), "{text}");
        assert!(lines[11].ends_with("Settings       effort off    temp 0    max 2048"), "{text}");
        assert!(!text.contains('█'), "{text}");
    }

    #[test]
    fn compact_header_and_turn_rows_follow_the_gutter() {
        let display = Display { color: true, width: 96, ink: Ink::test(ThemeName::Dark), ..Display::default() };
        let header = screen(&header_rows(&fixture_http("Qwen4-35B-A3B"), &Settings::default(), &display));
        assert!(header.contains("   BARE / CHAT   Qwen4-35B-A3B"), "{header}");
        assert!(header.lines().nth(1).unwrap().ends_with("●  127.0.0.1:8080"), "{header}");
        let you = screen(&you_rows("how are you", &display));
        assert_eq!(you, "   YOU      how are you");
        let long = screen(&you_rows(&"word ".repeat(30), &display));
        assert!(long.lines().skip(1).all(|line| line.starts_with("            word")), "{long}");
        assert!(long.lines().all(|line| theme::width(line) <= 93), "{long}");
    }

    #[test]
    fn prose_wraps_under_the_gutter_while_code_stays_flush_left() {
        let display = Display { color: true, width: 40, ink: Ink::test(ThemeName::Dark), ..Display::default() };
        let mut turn = TurnOutput::new("Qwen4", false, display);
        let mut spin = TurnSpinner::start(false, Instant::now());
        let mut out = Vec::new();
        let start = Instant::now();
        turn.event(
            StreamEvent::Content("one two three four five six seven eight nine\n```\nlet x = 1;\n```\n".into()),
            &mut spin,
            &mut out,
            start,
        )
        .unwrap();
        turn.finish(&mut out, start).unwrap();
        let text = strip_ansi(&String::from_utf8(out).unwrap());
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "   BARE     one two three four five");
        assert_eq!(lines[1], "            six seven eight nine");
        assert!(lines[2].starts_with("─────"), "{text}");
        assert_eq!(lines[3], "let x = 1;");
    }

    #[test]
    fn pasted_line_breaks_become_new_lines() {
        for pasted in ["one\rtwo\rthree", "one\r\ntwo\r\nthree", "one\ntwo\nthree"] {
            let mut buffer = Buffer::new();
            buffer.insert(pasted);
            assert_eq!(buffer.text(), "one\ntwo\nthree", "{pasted:?}");
        }
        let mut buffer = Buffer::new();
        buffer.insert("blank\r\rline");
        assert_eq!(buffer.text(), "blank\n\nline");
    }

    #[test]
    fn input_buffer_edits_lines_and_continuations() {
        let mut buffer = Buffer::new();
        for ch in "hello\\".chars() {
            apply_key(&mut buffer, KeyCode::Char(ch), KeyModifiers::NONE);
        }
        assert!(matches!(apply_key(&mut buffer, KeyCode::Enter, KeyModifiers::NONE), Key::Edited));
        buffer.insert("world");
        assert_eq!(buffer.text(), "hello\nworld");
        apply_key(&mut buffer, KeyCode::Char('w'), KeyModifiers::CONTROL);
        assert_eq!(buffer.text(), "hello\n");
        apply_key(&mut buffer, KeyCode::Backspace, KeyModifiers::NONE);
        assert_eq!(buffer.text(), "hello");
        assert!(matches!(apply_key(&mut buffer, KeyCode::Enter, KeyModifiers::NONE), Key::Submit));
        assert!(matches!(apply_key(&mut buffer, KeyCode::Char('c'), KeyModifiers::CONTROL), Key::Edited));
        assert!(buffer.is_empty());
        assert!(matches!(apply_key(&mut buffer, KeyCode::Char('d'), KeyModifiers::CONTROL), Key::Exit));
    }

    #[test]
    fn input_row_paints_the_panel_and_placeholder() {
        let display = Display { color: true, prompt: true, width: 96, ink: Ink::test(ThemeName::Dark), ..Display::default() };
        let mut out = Vec::new();
        draw_input(&mut out, &display, &Buffer::new(), 0).unwrap();
        let raw = String::from_utf8(out).unwrap();
        let text = strip_ansi(&raw);
        assert!(text.contains("    ❯   Type a message"), "{text:?}");
        assert!(text.contains("/help commands"), "{text:?}");
        assert!(raw.contains("48;2;27;30;35m"), "panel background missing");
        assert!(raw.contains("48;2;34;211;238m"), "accent cursor block missing");
    }

    #[test]
    fn slash_theme_reports_and_rejects_unknown_names() {
        let mut settings = Settings::default();
        let mut out = Vec::new();
        let mut display = Display::default();
        assert_eq!(
            command("/theme", &mut settings, &mut Vec::new(), None, "m", &[], &mut display, &mut out).unwrap(),
            Next::Continue
        );
        assert_eq!(
            command("/theme sepia", &mut settings, &mut Vec::new(), None, "m", &[], &mut display, &mut out).unwrap(),
            Next::Continue
        );
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("Theme dark · /theme dark or /theme light to change"), "{text}");
        assert!(text.contains("Usage /theme [dark|light]"), "{text}");
    }
    use super::*;
    use std::net::TcpListener;
    use std::sync::mpsc;

    struct Mock(mpsc::Sender<GenerateParams>);

    impl InferenceBackend for Mock {
        fn model_id(&self) -> &str {
            "fixture-model"
        }

        fn generate_stream(
            &mut self,
            params: &GenerateParams,
            event: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            self.0.send(params.clone()).unwrap();
            if params.prompt == "fail this turn" {
                event(StreamEvent::Content("partial".into()));
                return Err("fixture stream error".into());
            }
            event(StreamEvent::Start {
                prompt_tokens: 100,
                cached_tokens: 18,
            });
            event(StreamEvent::Reasoning("Think".into()));
            event(StreamEvent::Reasoning(" it through.".into()));
            event(StreamEvent::Content("Answer".into()));
            event(StreamEvent::Content(" ✓".into()));
            Ok(GenerateStats {
                prompt_tokens: 100,
                completion_tokens: 5,
                cached_tokens: 18,
                accept_rate_pct: Some(88.5),
                finish_reason: "stop".into(),
                ..Default::default()
            })
        }
    }

    #[test]
    fn authenticated_http_repl_keeps_history_and_recovers_after_failure() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let (tx, requests) = mpsc::channel();
        let server = thread::spawn(move || {
            bare_server::serve_connections(
                listener.incoming().take(7),
                Mock(tx),
                bare_server::ServeConfig {
                    api_key: Some("fixture-secret".into()),
                    ..Default::default()
                },
            )
            .unwrap();
        });

        let client =
            HttpClient::connect(&format!("{url}/v1/"), Some("fixture-secret".into()), None)
                .unwrap();
        let mut input = &b"/effort xhigh\n/temp 0.5\n/temp NaN\n/max-tokens 23\nfirst line \\\n  second line\n/think\nfollow up\nfail this turn\nrecover\n/clear\n/stats\nfresh\n/system clear\nsystem gone\n/exit\nignored\n"[..];
        let mut output = Vec::new();
        repl(
            Transport::Http(client),
            Settings {
                system: Some("Be concise.".into()),
                ..Default::default()
            },
            &mut input,
            &mut output,
            Display::default(),
        )
        .unwrap();
        server.join().unwrap();
        let turns: Vec<_> = requests.into_iter().collect();
        assert_eq!(turns.len(), 6);
        assert_eq!(turns[0].prompt, "first line \n  second line");
        assert_eq!(turns[0].reasoning_effort, 0.99);
        assert_eq!(turns[0].max_tokens, 23);
        assert_eq!(turns[0].temperature, 0.5);
        assert_eq!(
            turns[0].messages[0],
            json!({"role":"system","content":"Be concise."})
        );
        assert_eq!(turns[1].messages.len(), 4);
        assert_eq!(
            turns[1].messages[2],
            json!({
                "role":"assistant","content":"Answer ✓","reasoning_content":"Think it through."
            })
        );
        assert_eq!(turns[3].messages.len(), 6);
        assert!(turns[3]
            .messages
            .iter()
            .all(|m| m["content"] != "fail this turn" && m["content"] != "partial"));
        assert_eq!(
            turns[4].messages,
            [
                json!({"role":"system","content":"Be concise."}),
                json!({"role":"user","content":"fresh"})
            ]
        );
        assert_eq!(
            turns[5].messages,
            [json!({"role":"user","content":"system gone"})]
        );

        let output = String::from_utf8(output).unwrap();
        assert!(output.contains("BARE / CHAT"));
        assert!(output.contains("●  127.0.0.1:"));
        assert!(output.contains(&url));
        assert!(output.contains("fixture-model"));
        // Thinking is collapsed by default across all 5 succeeding turns.
        assert_eq!(output.matches("(/think to expand)").count(), 5);
        // `/think` expanded the first turn's reasoning block on demand.
        assert_eq!(output.matches("┌─ thinking").count(), 1);
        assert!(output.contains("│ Think it through."));
        assert!(output.contains("partial\n   ! Turn failed: fixture stream error"), "{output}");
        assert!(output.contains("temperature must be a finite number"));
        assert!(output.contains("Conversation cleared.") && output.contains("Stats off"));
        assert_eq!(output.matches("18 reused").count(), 3);
        assert!(output.contains("5 tok · TTFT "));
        assert!(!output.contains('\x1b'));
    }

    #[test]
    fn direct_runner_preserves_history_and_prints_ansi_and_expanded_thinking() {
        let (tx, requests) = mpsc::channel();
        let mut output = Vec::new();
        repl(
            Transport::Direct {
                backend: Box::new(Mock(tx)),
                max_seq_len: 64,
            },
            Settings {
                show_thinking: true,
                ..Settings::default()
            },
            &mut &b"/help\n/effort\nhello\nnext\n"[..],
            &mut output,
            Display {
                color: true,
                width: 76,
                ink: Ink::test(ThemeName::Dark),
                ..Display::default()
            },
        )
        .unwrap();
        let turns: Vec<_> = requests.into_iter().collect();
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0].reasoning_effort, 0.0);
        assert_eq!(turns[0].max_tokens, 64);
        assert_eq!(turns[1].messages[1]["content"], "Answer ✓");
        let raw = String::from_utf8(output).unwrap();
        // Painted in the dark theme: accent on the dark background.
        assert!(raw.contains("\x1b[1;38;2;34;211;238;48;2;14;15;17m   / CHAT"), "{raw:?}");
        let output = strip_ansi(&raw);
        assert!(output.contains("███████▄  ▄██████▄"), "{output}");
        assert!(output.contains("status   ● standalone"), "{output}");
        assert!(output.contains("Run it bare."), "{output}");
        assert!(output.contains("   BARE     ┌─ thinking"), "{output}");
        assert!(output.contains("            │ "), "{output}");
        assert!(output.contains("Reasoning effort off (0)"));
        assert!(output.contains("88.5% accept"));
    }

    #[test]
    fn code_fences_render_clean_rules_while_keeping_code_lines_clipboard_safe() {
        let display = Display {
            color: true,
            width: 60,
            ink: Ink::test(ThemeName::Dark),
            ..Display::default()
        };
        let mut fence = FenceStream::new(&display);
        let mut out = Vec::new();
        fence
            .push(
                "Here is `inline` code:\n\n```rust\npub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n```\n",
                &mut out,
            )
            .unwrap();
        fence.finish(&mut out).unwrap();
        let rendered = strip_ansi(&String::from_utf8(out).unwrap());
        assert!(rendered.contains("            Here is `inline` code:\n"), "{rendered}");
        assert!(rendered.contains("── rust ──"));
        assert!(!rendered.contains("```"));
        // Every code line remains flush with exact indentation (zero leading border chars).
        assert!(rendered.contains("\npub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n"));
    }

    #[test]
    fn spinner_starts_switches_to_thinking_and_clears_cleanly() {
        let mut spinner = TurnSpinner::start(false, Instant::now());
        spinner.set_thinking(Instant::now(), ThoughtTokens { count: 12, exact: true });
        let mut buf = Vec::new();
        spinner.stop_and_clear(&mut buf).unwrap();
        assert!(buf.is_empty());

        // Reasoning-only turns (empty content) auto-expand so the user never sees a blank answer.
        let start = Instant::now();
        let mut spin = TurnSpinner::start(false, start);
        let mut turn = TurnOutput::new("Qwen4", false, Display::default());
        let mut rendered = Vec::new();
        turn.event(
            StreamEvent::Reasoning("truncated mid-thought".into()),
            &mut spin,
            &mut rendered,
            start,
        )
        .unwrap();
        turn.finish(&mut rendered, start).unwrap();
        let text = String::from_utf8(rendered).unwrap();
        assert!(text.contains("┌─ thinking"));
        assert!(text.contains("│ truncated mid-thought"));
    }

    #[test]
    fn parses_endpoint_and_mode_without_loading_models() {
        for url in [
            "http://localhost:80/",
            "http://127.0.0.1:8080/v1",
            "http://[::1]:99/v1/",
            "http://[::1]",
        ] {
            let endpoint = Endpoint::parse(url).unwrap();
            assert!(!endpoint.url().ends_with('/'));
        }
        let endpoint = Endpoint::parse("http://[::1]:233/v1/").unwrap();
        assert_eq!(
            (
                endpoint.host.as_str(),
                endpoint.port,
                endpoint.authority.as_str()
            ),
            ("::1", 233, "[::1]:233")
        );
        for url in [
            "https://example.com",
            "http://",
            "http://::1:1",
            "http://localhost:0",
            "http://x:2\nHost:x",
            "http://root@example.com",
            "http://localhost/path",
        ] {
            assert!(Endpoint::parse(url).is_err(), "{url}");
        }
        let args = |s: &str| s.split_whitespace().map(str::to_owned).collect::<Vec<_>>();
        assert!(Options::parse(&[]).unwrap().http_mode());
        assert!(Options::parse(&args("--show-thinking"))
            .unwrap()
            .settings
            .show_thinking);
        assert!(Options::parse(&args("unused --url http://localhost"))
            .unwrap()
            .http_mode());
        let direct = Options::parse(&args("org/model --drafter dflash2 --spec --fp8-dense --draft-steps 5 --max-seq-len 2048 --exact-prefill --max-mem-gb 32 --ssd-cache-dir /tmp/cache --ssd-cache-gb 0.5")).unwrap();
        assert!(!direct.http_mode());
        assert!(direct.engine.use_spec && direct.engine.fp8_dense && direct.engine.exact_prefill);
        assert_eq!(direct.engine.draft_steps, 5);
        assert_eq!(direct.engine.max_seq_len, Some(2048));
        assert!(Options::parse(&args("--fp8-dense")).is_err());
        assert!(Options::parse(&args("--max-tokens 0")).is_err());
        assert!(Options::parse(&args("--top-p 1.2")).is_err());
        assert!(HttpClient::connect(DEFAULT_URL, Some("bad\r\nkey".into()), None).is_err());
    }

    #[test]
    fn http_parses_chunk_boundaries_and_explicit_model_override() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = thread::spawn(move || {
            for (index, socket) in listener.incoming().take(2).enumerate() {
                let mut socket = BufReader::new(socket.unwrap());
                let mut first = String::new();
                socket.read_line(&mut first).unwrap();
                let mut headers = String::new();
                while !headers.ends_with("\r\n\r\n") {
                    assert!(socket.read_line(&mut headers).unwrap() > 0);
                }
                if index == 0 {
                    assert!(first.starts_with("GET /v1/models "));
                    socket
                        .get_mut()
                        .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 11\r\n\r\n{\"data\":[]}")
                        .unwrap();
                } else {
                    assert!(first.starts_with("POST /v1/chat/completions "));
                    let length: usize = headers
                        .lines()
                        .find_map(|line| line.strip_prefix("Content-Length: "))
                        .unwrap()
                        .parse()
                        .unwrap();
                    let mut request = vec![0; length];
                    socket.read_exact(&mut request).unwrap();
                    let request: Value = serde_json::from_slice(&request).unwrap();
                    assert_eq!(request["model"], "explicit");
                    assert_eq!(request["stream"], true);
                    assert_eq!(request["stream_options"]["include_usage"], true);
                    let stream = socket.get_mut();
                    write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
                    )
                    .unwrap();
                    let body = concat!(
                        ": comment\r\ndata: {\"choices\":\r\n",
                        "data: [{\"delta\":{\"content\":\"text\"}}]}\r\n\r\n",
                        "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n\n",
                        "data: {\"choices\":[],\"usage\":{\"completion_tokens\":3,\"prompt_tokens\":9,",
                        "\"prompt_tokens_details\":{\"cached_tokens\":8},\"accept_rate_pct\":91.2}}\n\n",
                        "data: [DONE]\n\n",
                    ).as_bytes();
                    for chunk in body.chunks(11) {
                        write!(stream, "{:x};ext=yes\r\n", chunk.len()).unwrap();
                        stream.write_all(chunk).unwrap();
                        stream.write_all(b"\r\n").unwrap();
                    }
                    // The client may close immediately on [DONE].
                    let _ = stream.write_all(b"0\r\n\r\n");
                }
            }
        });
        let client = HttpClient::connect(&url, None, Some("explicit".into())).unwrap();
        let mut events = Vec::new();
        let stats = client
            .turn(
                &[json!({"role":"user","content":"hi"})],
                &Settings::default(),
                &CancelToken::default(),
                &mut |e| {
                    events.push(e);
                    true
                },
            )
            .unwrap();
        assert!(matches!(&events[..], [StreamEvent::Content(text)] if text == "text"));
        assert_eq!(stats.finish_reason, "length");
        assert_eq!(
            (
                stats.prompt_tokens,
                stats.completion_tokens,
                stats.cached_tokens,
                stats.accept_rate_pct,
            ),
            (9, 3, 8, Some(91.2))
        );
        server.join().unwrap();
    }

    #[test]
    fn rejects_truncated_streams_and_reports_unreachable_server() {
        let mut truncated = &b"data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n"[..];
        assert_eq!(
            parse_sse(&mut truncated, &mut |_e| true).unwrap_err(),
            "stream closed before [DONE]"
        );
        let socket = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let url = format!("http://{}", socket.local_addr().unwrap());
        drop(socket);
        let Err(error) = HttpClient::connect(&url, None, None) else {
            panic!("unexpected connection");
        };
        assert!(
            error.contains("Start bare serve <model>")
                && error.contains("bare chat <model_dir_or_hf_repo>")
        );
    }

    #[test]
    fn slash_model_switches_and_reports_the_active_adapter() {
        let mut settings = Settings::default();
        let mut history = Vec::new();
        let mut out = Vec::new();
        let models = vec![
            "/home/user/Qwen4-35B-A3B".to_owned(),
            "concise".to_owned(),
        ];
        assert!(command(
            "/model a",
            &mut settings,
            &mut history,
            None,
            "/home/user/Qwen4-35B-A3B",
            &models,
            &mut Display::default(),
            &mut out,
        )
        .unwrap()
            == Next::Continue);
        assert_eq!(settings.model.as_deref(), Some("a"));
        assert!(String::from_utf8(out.clone())
            .unwrap()
            .contains("Switched to model a"));

        out.clear();
        assert!(command(
            "/model",
            &mut settings,
            &mut history,
            None,
            "/home/user/Qwen4-35B-A3B",
            &models,
            &mut Display::default(),
            &mut out,
        )
        .unwrap()
            == Next::Continue);
        let shown = String::from_utf8(out).unwrap();
        assert!(shown.contains("Active model a"), "{shown}");
        assert!(shown.contains("Qwen4-35B-A3B"), "{shown}");
        assert!(shown.contains("concise"), "{shown}");

        out = Vec::new();
        assert!(command(
            "/model base",
            &mut settings,
            &mut history,
            None,
            "/home/user/Qwen4-35B-A3B",
            &[],
            &mut Display::default(),
            &mut out,
        )
        .unwrap()
            == Next::Continue);
        assert_eq!(settings.model.as_deref(), Some("base"));
    }

    fn stats_line(turn: &TurnOutput, stats: &GenerateStats) -> String {
        let mut out = Vec::new();
        render_turn_stats(&mut out, turn, stats, Duration::from_millis(900), &Display::default()).unwrap();
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn turn_stats_prefer_engine_decode_rate_over_visible_chunk_stopwatch() {
        // A 12-token reply: `</think>`, 10 visible tokens and EOS. Visible
        // chunks span only 9 decode steps (100ms..280ms at 20ms/step), but
        // `completion_tokens` counts all 12, so the stopwatch reads
        // 11 / 0.18s = 61.1 tok/s against the engine's true 50.0 tok/s.
        let mut turn = TurnOutput::new("Qwen4", false, Display::default());
        turn.first_token_ms = Some(100.0);
        turn.last_token_ms = Some(280.0);
        let mut stats = GenerateStats {
            completion_tokens: 12,
            decode_tok_s: Some(50.0),
            ..Default::default()
        };
        let line = stats_line(&turn, &stats);
        assert!(line.starts_with("            50.0 tok/s    12 tok · TTFT"), "{line}");
        assert!(!line.contains("61.1"), "{line}");

        // No (or a meaningless) server rate: fall back to the client stopwatch.
        for missing in [None, Some(0.0), Some(f64::NAN)] {
            stats.decode_tok_s = missing;
            let line = stats_line(&turn, &stats);
            assert!(line.contains("61.1 tok/s    12 tok"), "{line}");
        }
    }

    #[test]
    fn turn_stats_prefer_accepted_per_round_over_the_tree_percentage() {
        let line = |usage: Value| {
            let mut stats = GenerateStats::default();
            assert!(apply_sse_payload(&json!({"choices":[], "usage":usage}), &mut stats, &mut |_| true));
            stats_line(&TurnOutput::new("Muse", false, Display::default()), &stats)
        };
        let wide = line(json!({"accept_rate_pct":3.8, "mean_k":63.0, "accepted_per_round":2.394}));
        assert!(wide.contains(" · 2.4 acc/round · ") && !wide.contains("accept"), "{wide}");
        let none = line(json!({"accept_rate_pct":0.0, "accepted_per_round":0.0}));
        assert!(none.contains(" · 0.0 acc/round · "), "{none}");
        // Servers before `accepted_per_round`.
        let old = line(json!({"accept_rate_pct":88.5, "mean_k":4.0}));
        assert!(old.contains(" · 88.5% accept · ") && !old.contains("acc/round"), "{old}");
        let plain = line(json!({"completion_tokens":3}));
        assert!(!plain.contains("acc"), "{plain}");
    }

    /// Feeds OpenAI SSE payloads through the same path `bare chat` uses.
    fn render_sse_turn(payloads: &[Value]) -> (String, TurnOutput, GenerateStats) {
        let start = Instant::now();
        let mut spinner = TurnSpinner::start(false, start);
        let mut turn = TurnOutput::new("Qwen4", false, Display::default());
        let mut out = Vec::new();
        let mut stats = GenerateStats::default();
        for payload in payloads {
            assert!(apply_sse_payload(payload, &mut stats, &mut |event| {
                turn.event(event, &mut spinner, &mut out, start).is_ok()
            }));
        }
        if let Some(exact) = stats.reasoning_tokens {
            turn.exact_reasoning_tokens = Some(exact);
        }
        turn.finish(&mut out, start).unwrap();
        (String::from_utf8(out).unwrap(), turn, stats)
    }

    #[test]
    fn solospec_sse_distinguishes_sampling_from_short_greedy_turns() {
        for (sampled, proposed, label) in [
            (false, 217, "55/217 nodes · 7 trees"),
            (false, 0, "no proposals"),
            (true, 0, "target only"),
        ] {
            let (_, turn, stats) = render_sse_turn(&[json!({"choices":[],"usage":{
                "completion_tokens":64, "solospec":{"sampled":sampled, "proposed":proposed,
                "accepted":if proposed == 0 {0} else {55}, "trees":proposed / 31}
            }})]);
            let line = stats_line(&turn, &stats);
            assert!(line.contains("SoloSpec") && line.contains(label), "{line}");
            assert!(!line.contains("% accept"));
        }
    }

    #[test]
    fn collapsed_thought_is_exact_from_bare_serve_and_marked_estimate_otherwise() {
        // bare serve: the running count arrives with the first content delta, so
        // the header printed on the reasoning→content transition is already exact.
        let reasoning = "Weigh both options carefully before answering the user.";
        let (out, turn, stats) = render_sse_turn(&[
            json!({"choices":[{"delta":{"reasoning_content":reasoning,"reasoning_tokens":86}}]}),
            json!({"choices":[{"delta":{"content":"Yes.","reasoning_tokens":87}}]}),
            json!({"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{
                "completion_tokens":90,"completion_tokens_details":{"reasoning_tokens":87}}}),
        ]);
        assert!(out.contains("· 87 tok  (/think to expand)"), "{out}");
        assert!(!out.contains('~'), "{out}");
        assert_eq!(stats.reasoning_tokens, Some(87));
        assert_eq!(turn.reasoning_tokens(), ThoughtTokens { count: 87, exact: true });

        // A generic OpenAI-compatible server: no counts, so estimate with `~`.
        let (out, turn, stats) = render_sse_turn(&[
            json!({"choices":[{"delta":{"reasoning_content":reasoning}}]}),
            json!({"choices":[{"delta":{"content":"Yes."}}]}),
            json!({"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"completion_tokens":90}}),
        ]);
        let estimate = reasoning.chars().count().div_ceil(4);
        assert!(out.contains(&format!("· ~{estimate} tok  (/think to expand)")), "{out}");
        assert_eq!(stats.reasoning_tokens, None);
        assert_eq!(turn.reasoning_tokens(), ThoughtTokens { count: estimate, exact: false });

        // Usage-only exact counts (no live deltas) still reach `/think`.
        let (_, turn, _) = render_sse_turn(&[
            json!({"choices":[{"delta":{"reasoning_content":reasoning}}]}),
            json!({"choices":[{"delta":{},"finish_reason":"length"}],"usage":{
                "completion_tokens":40,"completion_tokens_details":{"reasoning_tokens":40}}}),
        ]);
        assert_eq!(turn.reasoning_tokens(), ThoughtTokens { count: 40, exact: true });

        // effort=off: zero reasoning tokens and no thought line at all.
        let (out, _, stats) = render_sse_turn(&[
            json!({"choices":[{"delta":{"content":"Hi."}}]}),
            json!({"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{
                "completion_tokens":3,"completion_tokens_details":{"reasoning_tokens":0}}}),
        ]);
        assert_eq!(stats.reasoning_tokens, Some(0));
        assert!(!out.contains("thought for") && !out.contains("tok"), "{out}");
    }

    /// Qwen4-like backend with a prefilled `<think>`: counts precede their text
    /// and the closing `</think>` count arrives after the last reasoning text.
    struct ExactThinker;

    impl InferenceBackend for ExactThinker {
        fn model_id(&self) -> &str {
            "exact-thinker"
        }

        fn generate_stream(
            &mut self,
            _params: &GenerateParams,
            event: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            for count in 1..=86 {
                event(StreamEvent::ReasoningTokens(count));
                event(StreamEvent::Reasoning(if count == 1 { "Hmm" } else { "." }.into()));
            }
            event(StreamEvent::ReasoningTokens(87));
            event(StreamEvent::Content("Done.".into()));
            Ok(GenerateStats {
                prompt_tokens: 9,
                completion_tokens: 90,
                finish_reason: "stop".into(),
                decode_tok_s: Some(42.0),
                reasoning_tokens: Some(87),
                ..Default::default()
            })
        }
    }

    fn assert_exact_thinker_output(output: &str) {
        assert!(output.contains("thought for ") && output.contains("· 87 tok  (/think to expand)"), "{output}");
        assert!(output.contains("┌─ thinking · ") && output.contains("s · 87 tok\n"), "{output}");
        assert!(output.contains("42.0 tok/s    90 tok · TTFT"), "{output}");
        assert!(!output.contains("~"), "{output}");
    }

    #[test]
    fn exact_reasoning_tokens_and_decode_rate_reach_chat_over_http_and_direct() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = thread::spawn(move || {
            bare_server::serve_connections(
                listener.incoming().take(2),
                ExactThinker,
                bare_server::ServeConfig::default(),
            )
            .unwrap();
        });
        let client = HttpClient::connect(&url, None, None).unwrap();
        let mut output = Vec::new();
        repl(
            Transport::Http(client),
            Settings::default(),
            &mut &b"why?\n/think\n/exit\n"[..],
            &mut output,
            Display::default(),
        )
        .unwrap();
        server.join().unwrap();
        assert_exact_thinker_output(&String::from_utf8(output).unwrap());

        let mut output = Vec::new();
        repl(
            Transport::Direct {
                backend: Box::new(ExactThinker),
                max_seq_len: 64,
            },
            Settings::default(),
            &mut &b"why?\n/think\n/exit\n"[..],
            &mut output,
            Display::default(),
        )
        .unwrap();
        assert_exact_thinker_output(&String::from_utf8(output).unwrap());
    }

    #[test]
    fn resolve_served_model_handles_indices_names_and_urls() {
        let served = vec![
            ServedModel {
                url: "http://127.0.0.1:8080".into(),
                authority: "127.0.0.1:8080".into(),
                id: "/home/u/Qwen4-35B-A3B".into(),
                is_base: true,
            },
            ServedModel {
                url: "http://127.0.0.1:8080".into(),
                authority: "127.0.0.1:8080".into(),
                id: "hermes".into(),
                is_base: false,
            },
            ServedModel {
                url: "http://127.0.0.1:8081".into(),
                authority: "127.0.0.1:8081".into(),
                id: "thinkingmachines/Inkling-2-Mini".into(),
                is_base: true,
            },
        ];
        let cur_url = "http://127.0.0.1:8080";
        let cur_base = "/home/u/Qwen4-35B-A3B";

        assert!(matches!(
            resolve_served_model("3", cur_url, cur_base, &served),
            ModelTarget::Switch(m) if m.id == "thinkingmachines/Inkling-2-Mini" && m.url == "http://127.0.0.1:8081"
        ));
        assert!(matches!(
            resolve_served_model("9", cur_url, cur_base, &served),
            ModelTarget::OutOfRange(3)
        ));
        assert!(matches!(
            resolve_served_model("inkling-2-mini", cur_url, cur_base, &served),
            ModelTarget::Switch(m) if m.url == "http://127.0.0.1:8081"
        ));
        assert!(matches!(
            resolve_served_model("inkling", cur_url, cur_base, &served),
            ModelTarget::Switch(m) if m.url == "http://127.0.0.1:8081"
        ));
        assert!(matches!(
            resolve_served_model("base", cur_url, cur_base, &served),
            ModelTarget::SameServer(s) if s == cur_base
        ));
        assert!(matches!(
            resolve_served_model(":8081", cur_url, cur_base, &served),
            ModelTarget::ConnectUrl(u) if u == "http://127.0.0.1:8081"
        ));
        assert!(matches!(
            resolve_served_model("http://10.0.0.2:9000", cur_url, cur_base, &served),
            ModelTarget::ConnectUrl(u) if u == "http://10.0.0.2:9000"
        ));
        assert!(matches!(
            resolve_served_model("custom-lora", cur_url, cur_base, &served),
            ModelTarget::SameServer(s) if s == "custom-lora"
        ));
    }

    #[test]
    fn handle_http_model_command_switches_between_served_models() {
        struct ModelServer(&'static str);
        impl InferenceBackend for ModelServer {
            fn model_id(&self) -> &str {
                self.0
            }
            fn generate_stream(
                &mut self,
                _: &GenerateParams,
                _: &mut dyn FnMut(StreamEvent) -> bool,
            ) -> Result<GenerateStats, String> {
                Ok(GenerateStats::default())
            }
        }

        let l1 = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let u1 = format!("http://{}", l1.local_addr().unwrap());
        let l2 = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let u2 = format!("http://{}", l2.local_addr().unwrap());

        let s1 = thread::spawn(move || {
            bare_server::serve_connections(
                l1.incoming().take(1),
                ModelServer("qwen4-base"),
                bare_server::ServeConfig::default(),
            )
            .unwrap();
        });
        let s2 = thread::spawn(move || {
            bare_server::serve_connections(
                l2.incoming().take(3),
                ModelServer("thinkingmachines/Inkling-2-Mini"),
                bare_server::ServeConfig::default(),
            )
            .unwrap();
        });

        let mut http = HttpClient::connect(&u1, None, None).unwrap();
        assert_eq!(http.model, "qwen4-base");
        http.discovered_models = vec![
            ServedModel {
                url: u1.clone(),
                authority: http.connection.endpoint.authority.clone(),
                id: "qwen4-base".into(),
                is_base: true,
            },
            ServedModel {
                url: u2.clone(),
                authority: u2.strip_prefix("http://").unwrap().to_owned(),
                id: "thinkingmachines/Inkling-2-Mini".into(),
                is_base: true,
            },
        ];

        let mut settings = Settings::default();
        let mut out = Vec::new();
        let notice = handle_http_model_command(
            "2",
            &mut http,
            &mut settings,
            &Display::default(),
            &mut out,
        )
        .unwrap();
        assert!(notice.is_some());
        assert_eq!(http.connection.endpoint.url(), u2);
        assert_eq!(http.model, "thinkingmachines/Inkling-2-Mini");
        assert_eq!(
            settings.model.as_deref(),
            Some("thinkingmachines/Inkling-2-Mini")
        );

        let mut out2 = Vec::new();
        let notice2 = handle_http_model_command(
            &u2,
            &mut http,
            &mut settings,
            &Display::default(),
            &mut out2,
        )
        .unwrap();
        assert!(notice2.is_some());
        assert_eq!(http.connection.endpoint.url(), u2);

        s1.join().unwrap();
        s2.join().unwrap();
    }

    #[test]
    fn scroll_start_matches_the_naive_scan_in_one_pass() {
        fn naive(line: &[char], cursor: usize, room: usize) -> usize {
            let mut start = 0;
            while line[start..cursor].iter().map(|&c| char_width(c)).sum::<usize>() >= room {
                start += 1;
            }
            start
        }
        let lines: Vec<Vec<char>> = ["", "hello world", "日本語のテキストとascii混在", "a\u{301}b\u{301}c", "x".repeat(300).as_str()]
            .iter()
            .map(|l| l.chars().collect())
            .collect();
        for line in &lines {
            for room in [4, 5, 7, 16, 80] {
                for cursor in 0..=line.len() {
                    assert_eq!(scroll_start(line, cursor, room), naive(line, cursor, room));
                }
            }
        }
        // A long pasted line stays a single linear pass per draw.
        let long = vec!['y'; 200_000];
        let started = Instant::now();
        assert_eq!(scroll_start(&long, long.len(), 70), long.len() - 69);
        assert!(started.elapsed() < Duration::from_millis(200));
    }

    #[test]
    fn reasoning_char_count_is_kept_incrementally() {
        let mut out = Vec::new();
        let start = Instant::now();
        let mut spinner = TurnSpinner::start(false, start);
        let mut turn = TurnOutput::new("m", false, Display::default());
        for chunk in ["Thïnk", "", " 日本", "ing…"] {
            turn.event(StreamEvent::Reasoning(chunk.into()), &mut spinner, &mut out, start).unwrap();
        }
        assert_eq!(turn.reasoning_chars, turn.reasoning.chars().count());
        assert_eq!(turn.reasoning_chars, 12);
        // max(3 chunks, ceil(12 / 4))
        assert_eq!(turn.approx_reasoning_tokens(), 3);
        turn.event(StreamEvent::Reasoning("x".into()), &mut spinner, &mut out, start).unwrap();
        assert_eq!(turn.approx_reasoning_tokens(), 4);
    }

    /// Serves one `/v1/models` reply after `delay`; returns its URL.
    fn slow_models_server(id: &'static str, delay: Duration) -> String {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            while reader.read_line(&mut line).unwrap_or(0) > 0 && line != "\r\n" {
                line.clear();
            }
            thread::sleep(delay);
            let body = json!({"data":[{"id":id},{"id":format!("{id}-lora")}]}).to_string();
            let _ = write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
        });
        url
    }

    #[test]
    fn parallel_model_discovery_keeps_port_order_within_one_timeout() {
        let delay = Duration::from_millis(70);
        let closed = {
            let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
            format!("http://{}", listener.local_addr().unwrap())
        };
        let urls = vec![
            slow_models_server("a", delay),
            closed,
            slow_models_server("b", Duration::ZERO),
            slow_models_server("c", delay),
            slow_models_server("d", delay),
        ];
        let started = Instant::now();
        let probes = probe_models_parallel(&urls, None, Duration::from_millis(500));
        let elapsed = started.elapsed();
        let ids: Vec<Option<Vec<String>>> = probes
            .iter()
            .map(|p| p.as_ref().map(|m| m.iter().map(|m| m.id.clone()).collect()))
            .collect();
        assert_eq!(
            ids,
            [
                Some(vec!["a".into(), "a-lora".into()]),
                None,
                Some(vec!["b".into(), "b-lora".into()]),
                Some(vec!["c".into(), "c-lora".into()]),
                Some(vec!["d".into(), "d-lora".into()]),
            ]
        );
        assert!(probes[0].as_ref().unwrap()[0].is_base && !probes[0].as_ref().unwrap()[1].is_base);
        assert_eq!(probes[2].as_ref().unwrap()[0].url, urls[2]);
        // Sequential probing would take at least 3 × 70ms.
        assert!(elapsed < Duration::from_millis(200), "{elapsed:?}");
    }

    #[test]
    fn cancel_unblocks_an_http_turn_waiting_on_prefill() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let (accepted_tx, accepted) = mpsc::channel();
        // Detached: it only has to outlive the cancel.
        thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            accepted_tx.send(()).unwrap();
            // Never answer: the client sits in "prefill" until cancelled.
            thread::sleep(Duration::from_secs(3));
            drop(stream);
        });
        let client = HttpClient {
            default_effort: None,
            connection: HttpConnection::new(&url, None, Duration::from_secs(30), Duration::from_secs(30))
                .unwrap(),
            base_model: "m".into(),
            model: "m".into(),
            available_models: Vec::new(),
            discovered_models: Vec::new(),
        };
        let cancel = CancelToken::default();
        let canceller = {
            let cancel = cancel.clone();
            thread::spawn(move || {
                accepted.recv().unwrap();
                thread::sleep(Duration::from_millis(50));
                cancel.cancel();
            })
        };
        let started = Instant::now();
        let result = client.turn(
            &[json!({"role":"user","content":"hi"})],
            &Settings::default(),
            &cancel,
            &mut |_| true,
        );
        assert!(result.is_err());
        assert!(cancel.is_cancelled());
        assert!(started.elapsed() < Duration::from_secs(2), "{:?}", started.elapsed());
        canceller.join().unwrap();
    }

    /// Streams `partial`, then cancels (when `cancel_after_content`, else
    /// before any content), then tries to stream more.
    struct Cancelling {
        cancel: CancelToken,
        cancel_after_content: bool,
        refused: Arc<AtomicBool>,
    }

    impl InferenceBackend for Cancelling {
        fn model_id(&self) -> &str {
            "fixture-model"
        }

        fn generate_stream(
            &mut self,
            _params: &GenerateParams,
            event: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            event(StreamEvent::Reasoning("hmm".into()));
            if self.cancel_after_content {
                event(StreamEvent::Content("partial".into()));
            }
            self.cancel.cancel();
            if !event(StreamEvent::Content(" more".into())) {
                self.refused.store(true, Ordering::SeqCst);
                return Ok(GenerateStats::default());
            }
            event(StreamEvent::Content(" never".into()));
            Ok(GenerateStats::default())
        }
    }

    #[test]
    fn cancelled_turn_keeps_partial_content_or_pops_the_unanswered_message() {
        for cancel_after_content in [true, false] {
            let cancel = CancelToken::default();
            let refused = Arc::new(AtomicBool::new(false));
            let mut transport = Transport::Direct {
                backend: Box::new(Cancelling {
                    cancel: cancel.clone(),
                    cancel_after_content,
                    refused: Arc::clone(&refused),
                }),
                max_seq_len: 4096,
            };
            let settings = Settings::default();
            let mut history = vec![json!({"role":"system","content":"s"})];
            let mut last_thought = None;
            let mut out = Vec::new();
            chat_turn(
                &mut transport,
                &settings,
                &mut history,
                "hello".into(),
                &mut out,
                &Display::default(),
                &cancel,
                &mut last_thought,
            )
            .unwrap();
            let out = String::from_utf8(out).unwrap();
            assert!(refused.load(Ordering::SeqCst), "the stream must be told to stop");
            assert!(out.contains("Cancelled."), "{out}");
            assert!(!out.contains("more") && !out.contains("never"), "{out}");
            assert!(!out.contains("Turn failed") && !out.contains("tok/s"), "{out}");
            // The partial thought collapses and stays expandable via /think.
            assert_eq!(out.matches("(/think to expand)").count(), 1, "{out}");
            assert_eq!(last_thought.as_ref().map(|t| t.text.as_str()), Some("hmm"));
            if cancel_after_content {
                assert!(out.contains("partial"));
                assert_eq!(
                    history[1..],
                    [
                        json!({"role":"user","content":"hello"}),
                        json!({"role":"assistant","content":"partial"}),
                    ]
                );
            } else {
                assert_eq!(history, [json!({"role":"system","content":"s"})]);
            }
        }
    }

    #[test]
    fn only_esc_and_ctrl_c_cancel_a_turn() {
        use crossterm::event::{KeyEvent, KeyEventState};
        let key = |code, modifiers, kind| {
            Event::Key(KeyEvent { code, modifiers, kind, state: KeyEventState::NONE })
        };
        assert!(is_cancel_key(&key(KeyCode::Esc, KeyModifiers::NONE, KeyEventKind::Press)));
        assert!(is_cancel_key(&key(KeyCode::Char('c'), KeyModifiers::CONTROL, KeyEventKind::Press)));
        assert!(!is_cancel_key(&key(KeyCode::Char('c'), KeyModifiers::NONE, KeyEventKind::Press)));
        assert!(!is_cancel_key(&key(KeyCode::Esc, KeyModifiers::NONE, KeyEventKind::Release)));
        assert!(!is_cancel_key(&Event::Resize(80, 24)));
    }

    #[test]
    fn body_is_a_framed_bufread_over_chunked_streams() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            while reader.read_line(&mut line).unwrap_or(0) > 0 && line != "\r\n" {
                line.clear();
            }
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nab\nc\r\n3\r\nd\ne\r\n0\r\n\r\ntrailing junk")
                .unwrap();
        });
        let conn = HttpConnection::new(&url, None, Duration::from_secs(5), Duration::from_secs(5)).unwrap();
        let mut body = conn.request("GET", "/", None).unwrap();
        let lines: Vec<String> = (&mut body).lines().map(Result::unwrap).collect();
        assert_eq!(lines, ["ab", "cd", "e"]);
        server.join().unwrap();
    }

    #[test]
    fn checkpoint_commands_dispatch_over_direct_backend() {
        use bare_server::checkpoints::{
            CheckpointError, CheckpointSelectorDto, CheckpointSummaryDto, CheckpointTierDto,
            RestoreCheckpointRequest, RestoreCheckpointResponse, SaveCheckpointRequest,
            SaveCheckpointResponse, VerifyCheckpointResponse,
        };

        struct PlainBackend;
        impl InferenceBackend for PlainBackend {
            fn model_id(&self) -> &str {
                "plain"
            }
            fn generate_stream(
                &mut self,
                _: &GenerateParams,
                _: &mut dyn FnMut(StreamEvent) -> bool,
            ) -> Result<bare_server::GenerateStats, String> {
                Ok(bare_server::GenerateStats::default())
            }
        }

        struct CkptBackend {
            summary: CheckpointSummaryDto,
        }
        impl InferenceBackend for CkptBackend {
            fn model_id(&self) -> &str {
                "ckpt-mock"
            }
            fn generate_stream(
                &mut self,
                _: &GenerateParams,
                _: &mut dyn FnMut(StreamEvent) -> bool,
            ) -> Result<bare_server::GenerateStats, String> {
                Ok(bare_server::GenerateStats::default())
            }
            fn save_checkpoint(
                &mut self,
                req: &SaveCheckpointRequest,
            ) -> Result<SaveCheckpointResponse, CheckpointError> {
                Ok(SaveCheckpointResponse {
                    checkpoint: CheckpointSummaryDto {
                        tag: req.tag.clone(),
                        tier: req.tier,
                        pinned: req.pin,
                        ..self.summary.clone()
                    },
                    written_bytes: 4096,
                })
            }
            fn restore_checkpoint(
                &mut self,
                req: &RestoreCheckpointRequest,
            ) -> Result<RestoreCheckpointResponse, CheckpointError> {
                Ok(RestoreCheckpointResponse {
                    id: 7,
                    tier: req.min_tier,
                    restored_tokens: 128,
                    reprefill_tokens: 5,
                })
            }
            fn list_checkpoints(&self) -> Result<Vec<CheckpointSummaryDto>, CheckpointError> {
                Ok(vec![self.summary.clone()])
            }
            fn verify_checkpoint(
                &self,
                _: &CheckpointSelectorDto,
            ) -> Result<VerifyCheckpointResponse, CheckpointError> {
                Ok(VerifyCheckpointResponse {
                    id: 7,
                    valid: true,
                    pages_checked: 2,
                    bytes_checked: 8192,
                    error: None,
                })
            }
            fn unpin_checkpoint(
                &mut self,
                _: &CheckpointSelectorDto,
            ) -> Result<(), CheckpointError> {
                Ok(())
            }
        }

        let summary = CheckpointSummaryDto {
            id: 7,
            parent_id: None,
            tag: Some("main".to_owned()),
            tier: CheckpointTierDto::KvRestore,
            created_unix_ms: 1_798_000_000_000,
            committed_tokens: 133,
            stored_bytes: 8192,
            pinned: true,
        };
        let display = Display::default();
        let mut transport = Transport::Direct {
            backend: Box::new(CkptBackend { summary }),
            max_seq_len: 1024,
        };
        let run = |transport: &mut Transport, line: &str| {
            let cmd = crate::chat_checkpoints::parse_chat_checkpoint_command(line)
                .unwrap()
                .unwrap();
            let mut out = Vec::new();
            handle_checkpoint_command(&cmd, transport, &display, &mut out).unwrap();
            String::from_utf8(out).unwrap()
        };

        assert!(run(&mut transport, "/save main").contains("Saved checkpoint #7 tag=main tier=bitwise"));
        assert!(run(&mut transport, "/checkpoints").contains("#7 root tag=main tier=kv tokens=133"));
        assert!(run(&mut transport, "/verify main").contains("Checkpoint #7 is valid"));
        assert!(run(&mut transport, "/load id:7").contains("Restored checkpoint #7 at tier=kv"));
        assert!(run(&mut transport, "/unpin main").contains("Unpinned checkpoint 'main'"));

        // Default-unsupported backend reports a clean error notice.
        let mut plain = Transport::Direct {
            backend: Box::new(PlainBackend),
            max_seq_len: 1024,
        };
        let err_out = run(&mut plain, "/checkpoints");
        assert!(err_out.contains("checkpoints are unavailable"), "{err_out}");

        // `/help checkpoints` renders the checkpoint help text.
        let mut help_out = Vec::new();
        let mut settings = Settings::default();
        let mut history = Vec::new();
        let mut disp = Display::default();
        command(
            "/help checkpoints",
            &mut settings,
            &mut history,
            None,
            "m",
            &[],
            &mut disp,
            &mut help_out,
        )
        .unwrap();
        let help = String::from_utf8(help_out).unwrap();
        assert!(help.contains("/save [tag]"), "{help}");
        assert!(help.contains("/unpin <id:N|tag>"), "{help}");
    }

    #[test]
    fn checkpoint_commands_dispatch_over_http_client() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let seen = Arc::new(Mutex::new(Vec::<String>::new()));
        let seen_server = Arc::clone(&seen);
        let server = thread::spawn(move || {
            for _ in 0..5 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut head = String::new();
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    head.push_str(&line);
                    if line == "\r\n" || line == "\n" || line.is_empty() {
                        break;
                    }
                }
                let content_len = head
                    .lines()
                    .find_map(|l| l.strip_prefix("Content-Length:"))
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .unwrap_or(0);
                let mut req_body = vec![0u8; content_len];
                if content_len > 0 {
                    reader.read_exact(&mut req_body).unwrap();
                }
                assert!(head.contains("Authorization: Bearer tok\r\n"), "{head}");
                let req_line = head.lines().next().unwrap_or("").to_owned();
                seen_server.lock().unwrap().push(req_line.clone());
                let summary = r#"{"id":7,"tag":"main","tier":"kv_restore","created_unix_ms":1,"committed_tokens":133,"stored_bytes":8192,"pinned":true}"#;
                let (status, body) = match req_line.as_str() {
                    "POST /v1/bare/checkpoints HTTP/1.1" => (
                        "201 Created",
                        format!(r#"{{"checkpoint":{summary},"written_bytes":4096}}"#),
                    ),
                    "GET /v1/bare/checkpoints HTTP/1.1" => {
                        ("200 OK", format!(r#"{{"checkpoints":[{summary}]}}"#))
                    }
                    "POST /v1/bare/checkpoints/verify HTTP/1.1" => (
                        "200 OK",
                        r#"{"id":7,"valid":true,"pages_checked":2,"bytes_checked":8192}"#.to_owned(),
                    ),
                    "POST /v1/bare/checkpoints/restore HTTP/1.1" => (
                        "200 OK",
                        r#"{"id":7,"tier":"kv_restore","restored_tokens":128,"reprefill_tokens":5}"#
                            .to_owned(),
                    ),
                    "POST /v1/bare/checkpoints/unpin HTTP/1.1" => {
                        ("200 OK", r#"{"unpinned":true}"#.to_owned())
                    }
                    other => panic!("unexpected request line: {other}"),
                };
                write!(
                    stream,
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
            }
        });

        let connection = HttpConnection::new(
            &url,
            Some("tok".to_owned()),
            Duration::from_secs(5),
            Duration::from_secs(5),
        )
        .unwrap();
        let mut transport = Transport::Http(HttpClient {
            connection,
            default_effort: None,
            base_model: "m".to_owned(),
            model: "m".to_owned(),
            available_models: vec!["m".to_owned()],
            discovered_models: Vec::new(),
        });
        let display = Display::default();
        let run = |transport: &mut Transport, line: &str| {
            let cmd = crate::chat_checkpoints::parse_chat_checkpoint_command(line)
                .unwrap()
                .unwrap();
            let mut out = Vec::new();
            handle_checkpoint_command(&cmd, transport, &display, &mut out).unwrap();
            String::from_utf8(out).unwrap()
        };

        assert!(run(&mut transport, "/save main --tier kv").contains("Saved checkpoint #7 tag=main"));
        assert!(run(&mut transport, "/checkpoints").contains("#7 root tag=main tier=kv"));
        assert!(run(&mut transport, "/verify id:7").contains("Checkpoint #7 is valid"));
        assert!(run(&mut transport, "/load main").contains("Restored checkpoint #7 at tier=kv"));
        assert!(run(&mut transport, "/unpin main").contains("Unpinned checkpoint 'main'"));
        server.join().unwrap();
        assert_eq!(seen.lock().unwrap().len(), 5);
    }
}

