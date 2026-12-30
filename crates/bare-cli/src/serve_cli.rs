//! Terminal-only presentation for serve. Startup events originate on the loader
//! thread. The renderer never opens a socket or waits on the inference worker.
use crate::theme::{
    self, clip, group, width, Ink, Row, ThemeName, ACCENT, ACCENT_BOLD, FG, MUTED, RULE, STRONG,
    WARN,
};
use crate::{monitor_cli, qwen4_cli, DrafterChoice, EngineOptions, VERSION};
use bare_model::startup::{self, Event, Step};
use bare_server::monitor::{LiveMonitor, MonitorSnapshot, UnifiedMemory};
use bare_server::{SamplingDefaults, ServeConfig};
use crossterm::event::{self, Event as Input, KeyCode, KeyEventKind, KeyModifiers};
use signal_hook::consts::{SIGHUP, SIGINT, SIGQUIT, SIGTERM};
use std::io::{self, IsTerminal, Write};
use std::path::Path;
use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    mpsc, Arc,
};
use std::thread;
use std::time::{Duration, Instant};

const LEFT: usize = 3;
/// Ready transition: hold the finished checklist, slide it off, reveal the body.
const HOLD_MS: usize = 500;
const SLIDE_MS: usize = 55;
const REVEAL_MS: usize = 32;

fn name(step: Step) -> &'static str {
    match step {
        Step::Plan => "Config and memory plan",
        Step::Shortlist => "Draft shortlist",
        Step::Weights => "Target weights",
        Step::Adapters => "LoRA adapters",
        Step::Dflash => "DFlash2 drafter",
        Step::Dspark => "DSpark drafter",
        Step::SoloSpec => "SoloSpec drafter",
        Step::Mtp(_) => "MTP drafter",
        Step::Graphs => "CUDA graphs",
        Step::Cache => "Prefix cache",
    }
}

fn clean(s: &str) -> String {
    s.chars().filter(|c| !c.is_control()).collect()
}

/// `(sampling, penalties)` dashboard rows for the configured `--default-*` values;
/// empty when none is set, so the default dashboard is unchanged.
fn sampling_rows(d: &SamplingDefaults) -> Vec<(&'static str, String)> {
    let join = |parts: Vec<String>| (!parts.is_empty()).then(|| parts.join(" · "));
    let sampling = join(
        [
            d.temperature.map(|t| format!("T {t}")),
            d.top_p.map(|p| format!("top-p {p}")),
            d.top_k.map(|k| format!("top-k {}", if k == 0 { "off".into() } else { k.to_string() })),
            d.min_p.map(|p| format!("min-p {p}")),
        ]
        .into_iter()
        .flatten()
        .collect(),
    );
    let penalties = join(
        [
            d.presence_penalty.map(|p| format!("presence {p}")),
            d.repetition_penalty.map(|r| format!("repetition {r}")),
        ]
        .into_iter()
        .flatten()
        .collect(),
    );
    [("sampling", sampling), ("penalties", penalties)]
        .into_iter()
        .filter_map(|(key, value)| value.map(|v| (key, v)))
        .collect()
}

/// Plain-mode startup line for configured sampling defaults, if any.
fn sampling_line(d: &SamplingDefaults) -> Option<String> {
    let rows = sampling_rows(d);
    (!rows.is_empty()).then(|| {
        let parts: Vec<String> = rows.into_iter().map(|(_, v)| v).collect();
        format!("  default sampling · {}", parts.join(" · "))
    })
}

#[derive(Default)]
struct Live {
    active: usize,
    queued: usize,
    served: u64,
    seconds: u64,
    memory: Option<(u64, u64)>,
}

struct Screen {
    model: String,
    /// What the user passed: a local path or a Hugging Face repo.
    path: String,
    bind: String,
    auth: bool,
    lanes: usize,
    /// Operator `--default-*` sampling; shown only when configured.
    sampling: SamplingDefaults,
    /// `EXACT` or `FAST`, first on the engine line.
    mode: &'static str,
    quant: String,
    draft_steps: String,
    adapters: Vec<(String, bool)>,
    merged: bool,
    projection: Option<startup::Projection>,
    warning: Option<String>,
    diagnostics: Vec<String>,
    steps: Vec<Step>,
    times: Vec<(Step, Duration)>,
    current: Step,
    since: Duration,
    progress: Option<(usize, usize)>,
    context: Option<usize>,
    prefill: Option<usize>,
    shortlist: Option<usize>,
    cache: Option<u64>,
    ready: Option<Duration>,
    live: Live,
}

/// Column where step details and the right-hand ready column start.
const DETAIL: usize = 33;

impl Screen {
    fn new(
        model: &Path,
        bind: &str,
        opts: &EngineOptions,
        lanes: usize,
        auth: bool,
        warning: Option<String>,
    ) -> Self {
        let flags = &opts.lora_flags;
        let adapters = flags
            .specs
            .iter()
            .filter_map(|s| qwen4_cli::parse_lora_name(s).ok())
            .map(|(n, _)| (clean(&n), flags.merge || flags.default.as_ref() == Some(&n)))
            .collect();
        let short = model
            .file_name()
            .unwrap_or(model.as_os_str())
            .to_string_lossy();
        Self {
            model: clean(&short),
            path: clean(&model.to_string_lossy()),
            bind: clean(bind),
            auth,
            lanes,
            sampling: SamplingDefaults::default(),
            mode: match opts.exec_mode {
                bare_model::ExecMode::Exact => "EXACT",
                bare_model::ExecMode::Fast => "FAST",
            },
            quant: if opts.fp8_dense {
                "NVFP4 + FP8"
            } else {
                "NVFP4 + BF16"
            }
            .into(),
            draft_steps: crate::format_draft_steps(opts.draft_steps),
            adapters,
            merged: flags.merge,
            projection: None,
            warning,
            diagnostics: Vec::new(),
            steps: vec![Step::Plan],
            times: Vec::new(),
            current: Step::Plan,
            since: Duration::ZERO,
            progress: None,
            context: opts.max_seq_len,
            prefill: None,
            shortlist: None,
            cache: None,
            ready: None,
            live: Live::default(),
        }
    }

    fn finish_step(&mut self, now: Duration) {
        // Paged loading repeats the adapter/drafter/graph sequence per lane.
        let elapsed = now.saturating_sub(self.since);
        if let Some((_, time)) = self
            .times
            .iter_mut()
            .find(|(step, _)| *step == self.current)
        {
            *time += elapsed;
        } else {
            self.times.push((self.current, elapsed));
        }
        self.since = now;
    }

    fn update(&mut self, event: Event, now: Duration) {
        match event {
            Event::Step(step) => {
                self.finish_step(now);
                self.current = step;
                if !self.steps.contains(&step) {
                    let i = self
                        .steps
                        .iter()
                        .position(|s| matches!(s, Step::Graphs | Step::Cache))
                        .unwrap_or(self.steps.len());
                    self.steps.insert(i, step);
                }
            }
            Event::Shards(i, n) => self.progress = Some((i, n)),
            Event::Experts(kind) => self.quant = self.quant.replacen("NVFP4", kind, 1),
            Event::Dense(kind) => self.quant = format!("NVFP4 + {}", kind.to_ascii_uppercase()),
            Event::Context(n) => self.context = Some(n),
            Event::Prefill(n) => self.prefill = Some(n),
            Event::CacheBytes(n) => self.cache = Some(n),
            Event::Shortlist(n) => self.shortlist = Some(n),
            Event::Projection(edit) => self.projection = Some(edit),
            Event::Diagnostic(message) => {
                let message = clean(&message);
                if !self.diagnostics.contains(&message) {
                    self.diagnostics.push(message);
                }
            }
        }
    }

    fn drafter(&self) -> Option<&'static str> {
        self.steps.iter().find_map(|step| match step {
            Step::Dflash => Some("DFlash2"),
            Step::Dspark => Some("DSpark"),
            Step::SoloSpec => Some("SoloSpec"),
            Step::Mtp(_) => Some("MTP"),
            _ => None,
        })
    }

    fn spec(&self) -> String {
        if let Some(Step::Mtp(depth)) = self.steps.iter().find(|s| matches!(s, Step::Mtp(_))) {
            return format!("MTP depth {depth} · spec on");
        }
        match self.drafter() {
            Some(name) => format!("{name} spec on"),
            None => "spec off".into(),
        }
    }

    fn context(&self) -> String {
        self.context.map(group).unwrap_or_else(|| "auto".into())
    }

    /// `EXACT · NVFP4 + FP8 · DFlash2 spec on · 262,144 ctx`
    fn engine_line(&self, sep: &str) -> String {
        [
            self.mode.to_owned(),
            self.quant.clone(),
            self.spec(),
            format!("{} ctx", self.context()),
        ]
        .join(sep)
    }

    fn local(&self) -> bool {
        ["127.", "localhost", "[::1]"]
            .iter()
            .any(|prefix| self.bind.starts_with(prefix))
    }

    /// `● loading · 3.2s` / `● ready · 17.4s`
    fn status(&self, now: Duration, spin: &str) -> Row {
        let (glyph, word, at) = match self.ready {
            Some(t) => ("●", "ready", t),
            None => (spin, "loading", now),
        };
        Row::new()
            .text(format!("{glyph} {word}"), ACCENT)
            .text(format!(" · {:.1}s", at.as_secs_f64()), MUTED)
    }

    fn hero(
        &self,
        theme_name: ThemeName,
        w: usize,
        h: usize,
        now: Duration,
        spin: &str,
    ) -> Vec<Row> {
        let end = w.saturating_sub(LEFT);
        let state = self.status(now, spin);
        let rule = || {
            Row::new()
                .at(LEFT)
                .text("─".repeat(end.saturating_sub(LEFT)), RULE)
        };
        if w < 60 || h < 22 {
            let brand = Row::new()
                .at(LEFT)
                .text("BARE", ACCENT_BOLD)
                .text(" / ", MUTED)
                .text("serve", MUTED);
            let room = end.saturating_sub(brand.width() + state.width() + 4);
            return vec![
                brand
                    .gap(2)
                    .text(clip(&self.model, room), STRONG)
                    .right(state, end),
                rule(),
            ];
        }
        let tagline = |left: Row| {
            let left_w = left.width();
            if left_w + 16 <= end {
                left.right(Row::new().text("Run it bare.", ACCENT), end)
            } else {
                left
            }
        };
        let mut rows = vec![Row::new()];
        if theme_name == ThemeName::Light && w >= 84 {
            for (i, logo) in theme::logo_rows().into_iter().enumerate() {
                let left = Row::new().at(6).append(logo).at(30);
                let field = |label: &str, value: &str, tone| {
                    left.clone()
                        .text(label, MUTED)
                        .at(45)
                        .text(clip(value, end - 45), tone)
                };
                rows.push(match i {
                    0 => left
                        .text("B A R E   /   S E R V E", STRONG)
                        .right(state.clone(), end),
                    2 => left.text("─".repeat(end - 30), RULE),
                    4 => field("Model", &self.model, STRONG),
                    6 => field("Endpoint", &format!("http://{}", self.bind), FG),
                    8 => field("Engine", &self.engine_line(" · "), FG),
                    _ => left,
                });
            }
            rows.push(Row::new());
            rows.push(tagline(
                Row::new().at(LEFT).text(format!("bare v{VERSION}"), MUTED),
            ));
            return rows;
        }
        let side = w >= 88;
        let col = if side { 54.max(end - 35) } else { 4 };
        let room = end.saturating_sub(col + 9);
        let info = |label: &str, value: Row| Row::new().text(label, MUTED).at(9).append(value);
        let fields = [
            Some(info("model", Row::new().text(clip(&self.model, room), STRONG))),
            None,
            Some(info("listen", Row::new().text(clip(&self.bind, room), FG))),
            None,
            Some(info("status", state.clone())),
        ];
        for (i, line) in theme::WORDMARK.iter().enumerate() {
            let mut row = Row::new().at(4).text(*line, FG);
            if i == 4 {
                row = row.text("   / SERVE", ACCENT_BOLD);
            }
            if let (true, Some(field)) = (side, &fields[i]) {
                row = row.at(col).append(field.clone());
            }
            rows.push(row);
        }
        if !side {
            rows.push(Row::new());
            rows.extend(fields.into_iter().flatten().map(|f| Row::new().at(4).append(f)));
        }
        rows.push(Row::new());
        rows.push(rule());
        let settings = format!("v{VERSION}   ·   {}", self.engine_line("   ·   "));
        let settings = if width(&settings) + 16 <= end.saturating_sub(LEFT) {
            settings
        } else {
            format!("v{VERSION} · {}", self.engine_line(" · "))
        };
        rows.push(tagline(
            Row::new()
                .at(LEFT)
                .text(clip(&settings, end.saturating_sub(LEFT)), MUTED),
        ));
        rows
    }

    /// What a step loaded, once known.
    fn step_detail(&self, step: Step) -> String {
        match step {
            Step::Plan => self.context.map(|n| format!("{} ctx", group(n))).unwrap_or_default(),
            Step::Shortlist => self
                .shortlist
                .map(|n| format!("{} tokens", group(n)))
                .unwrap_or_default(),
            Step::Weights => format!("{} dense", self.quant),
            Step::Adapters => self
                .adapters
                .iter()
                .map(|(name, default)| {
                    if *default {
                        format!("{name} (default)")
                    } else {
                        name.clone()
                    }
                })
                .collect::<Vec<_>>()
                .join(", "),
            Step::Dflash | Step::Dspark => format!("K {}", self.draft_steps),
            Step::SoloSpec => "LiteTree · 31 draft nodes".into(),
            Step::Mtp(depth) => format!("depth {depth}"),
            Step::Graphs => {
                if self.drafter().is_some() {
                    "verify + draft".into()
                } else {
                    "verify".into()
                }
            }
            Step::Cache => self
                .cache
                .map(|n| format!("RAM {}", theme::bytes(n)))
                .unwrap_or_default(),
        }
    }

    fn loading(&self, end: usize, now: Duration, spin: &str) -> Vec<Row> {
        let mut rows = vec![theme::strip("LOADING", &self.path, LEFT, end), Row::new()];
        for &step in &self.steps {
            let done = self.times.iter().find(|(s, _)| *s == step).map(|(_, t)| *t);
            let active = step == self.current && self.ready.is_none();
            let (glyph, glyph_tone, name_tone) = if active {
                (spin, ACCENT, STRONG)
            } else if done.is_some() || self.ready.is_some() {
                ("✓", ACCENT, FG)
            } else {
                ("·", RULE, MUTED)
            };
            let mut row = Row::new()
                .at(LEFT)
                .text(glyph, glyph_tone)
                .text(format!(" {}", name(step)), name_tone);
            let time = if active {
                Some((done.unwrap_or_default() + now.saturating_sub(self.since), FG))
            } else {
                done.map(|t| (t, MUTED))
            };
            let time_w = time.map_or(0, |_| 8);
            let room = end.saturating_sub(DETAIL + time_w + 1);
            match (active && step == Step::Weights, self.progress) {
                (true, Some((i, n))) if room >= 30 => {
                    let fraction = i as f64 / n.max(1) as f64;
                    row = row
                        .at(DETAIL)
                        .append(theme::meter(fraction, 24))
                        .text(format!("  {:.0}%", fraction * 100.0), ACCENT);
                }
                _ if active || done.is_some() || self.ready.is_some() => {
                    let detail = self.step_detail(step);
                    if !detail.is_empty() && room >= 8 {
                        row = row.at(DETAIL).text(clip(&detail, room), MUTED);
                    }
                }
                _ => {}
            }
            if let Some((t, tone)) = time {
                row = row.right(Row::new().text(format!("{:.1}s", t.as_secs_f64()), tone), end);
            }
            rows.push(row);
        }
        if let Some(edit) = &self.projection {
            rows.push(
                Row::new()
                    .at(LEFT)
                    .text(clip(&edit.to_string(), end.saturating_sub(LEFT)), MUTED),
            );
        }
        rows
    }

    fn details(&self, end: usize, spin: &str, interactive: bool) -> Vec<Row> {
        let kv = |key: &str, value: String| {
            Row::new().at(LEFT).text(key, MUTED).at(LEFT + 11).text(value, FG)
        };
        let mut left = vec![Row::new().at(LEFT).text("ENGINE", MUTED)];
        let (weights, dense) = self
            .quant
            .split_once(" + ")
            .unwrap_or((self.quant.as_str(), ""));
        let quant = if dense.is_empty() {
            format!("{weights} weights")
        } else {
            format!("{weights} weights · {dense} dense")
        };
        left.push(kv("quant", quant));
        left.push(kv(
            "drafter",
            match self.drafter() {
                Some("SoloSpec") => "SoloSpec · greedy · LiteTree".into(),
                Some("MTP") => self.spec(),
                Some(name) => format!("{name} · spec on · K {}", self.draft_steps),
                None => "none · spec off".into(),
            },
        ));
        left.push(kv("context", format!("{} tokens", self.context())));
        if let Some(n) = self.prefill {
            left.push(kv("prefill", format!("{}-row tier", group(n))));
        }
        left.push(kv(
            "shortlist",
            self.shortlist
                .map(|n| format!("{} tokens", group(n)))
                .unwrap_or_else(|| "off".into()),
        ));
        left.push(kv(
            "auth",
            match (self.auth, self.local()) {
                (true, _) => "on · API key required".into(),
                (false, true) => "off · local only".into(),
                (false, false) => "off · open to the network".into(),
            },
        ));
        for (key, value) in sampling_rows(&self.sampling) {
            left.push(kv(key, value));
        }
        if self.lanes > 1 {
            let mut lanes = format!("{}", self.lanes);
            if let Some(n) = self.cache {
                lanes.push_str(&format!(" · RAM cache {}", theme::bytes(n)));
            }
            left.push(kv("lanes", lanes));
        }

        let mut right = vec![Row::new().text("ADAPTERS", MUTED)];
        if let Some(edit) = &self.projection {
            right.push(
                Row::new()
                    .text("● ", ACCENT)
                    .text(format!("projection {}", edit.short_id), STRONG)
                    .text("   fixed", MUTED),
            );
        } else if self.adapters.is_empty() {
            right.push(
                Row::new()
                    .text("● ", ACCENT)
                    .text("base", STRONG)
                    .text("   default", MUTED),
            );
        } else {
            for (name, default) in &self.adapters {
                right.push(if *default {
                    Row::new()
                        .text("● ", ACCENT)
                        .text(name.clone(), STRONG)
                        .text("   default", MUTED)
                } else {
                    Row::new().text(format!("○ {name}"), MUTED)
                });
            }
            if !self.merged {
                right.push(Row::new().text("○ base", MUTED));
            }
        }
        right.push(Row::new());
        right.push(Row::new().text("MEMORY", MUTED));
        match self.live.memory {
            Some((used, total)) => {
                let gib = |n: u64| n as f64 / (1u64 << 30) as f64;
                right.push(Row::new().text(
                    format!("{:.1} / {:.1} GiB", gib(used), gib(total)),
                    STRONG,
                ));
                let fraction = used as f64 / total.max(1) as f64;
                right.push(
                    theme::meter(fraction, 30)
                        .text(format!("  {:.0}%", fraction * 100.0), ACCENT),
                );
            }
            None => right.push(Row::new().text("unavailable", MUTED)),
        }

        let mut rows = Vec::new();
        let right_col = LEFT + (end.saturating_sub(LEFT)) * 49 / 90;
        if end >= 84 {
            for i in 0..left.len().max(right.len()) {
                let mut row = left.get(i).cloned().unwrap_or_default();
                if let Some(cell) = right.get(i) {
                    row = row.at(right_col).append(cell.clone());
                }
                rows.push(row);
            }
        } else {
            rows.extend(left);
            rows.push(Row::new());
            rows.extend(right.into_iter().map(|r| Row::new().at(LEFT).append(r)));
        }

        rows.push(Row::new());
        rows.push(theme::strip(
            "ENDPOINTS",
            &format!("http://{}", self.bind),
            LEFT,
            end,
        ));
        rows.push(Row::new());
        for (group, paths) in [
            (
                "OpenAI",
                &["/v1/chat/completions", "/v1/completions", "/v1/models"][..],
            ),
            (
                "Anthropic",
                &["/v1/messages", "/v1/messages/count_tokens"][..],
            ),
            ("Telemetry", &["/telemetry/v1", "/metrics", "/health"][..]),
        ] {
            let mut line = Row::new().at(4).text(group, MUTED).at(17);
            for path in paths {
                if line.width() > 17 && line.width() + 3 + width(path) > end {
                    rows.push(line);
                    line = Row::new().at(17);
                }
                if line.width() > 17 {
                    line = line.gap(3);
                }
                line = line.text(*path, FG);
            }
            rows.push(line);
        }
        rows.push(Row::new());
        let gap = if end < 84 { 3 } else { 6 };
        let mut hints = Row::new().at(LEFT);
        for (cmd, label) in [
            ("bare chat", "talk"),
            if interactive { ("m", "monitor") } else { ("bare monitor", "watch") },
            ("bare bench", "measure"),
            ("ctrl+c", "stop"),
        ] {
            let item = Row::new().text(cmd, ACCENT).text(format!(" {label}"), MUTED);
            if hints.width() > LEFT && hints.width() + gap + item.width() > end {
                rows.push(hints);
                hints = Row::new().at(LEFT);
            }
            if hints.width() > LEFT {
                hints = hints.gap(gap);
            }
            hints = hints.append(item);
        }
        rows.push(hints);
        rows.push(Row::new());
        let l = &self.live;
        let (glyph, word) = if l.active > 0 {
            (spin, " serving  ")
        } else {
            ("●", " listening")
        };
        rows.push(
            Row::new()
                .at(LEFT)
                .text(glyph, ACCENT)
                .text(word, FG)
                .text(
                    format!(
                        "    {} active · {} queued · {} served · up {}:{:02}",
                        l.active,
                        l.queued,
                        l.served,
                        l.seconds / 60,
                        l.seconds % 60
                    ),
                    MUTED,
                ),
        );
        rows
    }
}

enum Message {
    Plan(Vec<Step>, usize),
    Load(Event, Duration),
    Preview,
    Stop,
}

/// One plain startup line: `  [ 12.4s] target weights · NVFP4 + FP8 dense`.
fn stamp(at: Duration, text: &str) -> String {
    format!("  [{:>5.1}s] {}", at.as_secs_f64(), clean(text))
}

fn plain_step(screen: &Screen, step: Step) -> String {
    let detail = screen.step_detail(step);
    let name = name(step).to_lowercase();
    if detail.is_empty() {
        name
    } else {
        format!("{name} · {detail}")
    }
}

pub(super) struct Display {
    tx: Option<mpsc::Sender<Message>>,
    worker: Option<thread::JoinHandle<()>>,
    start: Instant,
    _subscription: startup::Subscription,
}

impl Display {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn start(
        model: &Path,
        bind: &str,
        opts: &EngineOptions,
        lanes: usize,
        config: &mut ServeConfig,
        no_color: bool,
        verbose: bool,
        warning: Option<String>,
        preview: bool,
    ) -> Result<Self, String> {
        let start = Instant::now();
        let mut plain = None;
        let tty = io::stdout().is_terminal() && !no_color && std::env::var_os("NO_COLOR").is_none();
        let (tx, worker) = if tty {
            let (tx, rx) = mpsc::channel();
            let (ready, metrics) = mpsc::channel();
            config.on_listening = Some(ready);
            let mut screen =
                Screen::new(model, bind, opts, lanes, config.api_key.is_some(), warning);
            screen.sampling = config.sampling_defaults;
            if preview {
                screen.quant = "NVFP4 + FP8".into();
                if screen.adapters.is_empty() {
                    screen.adapters.push(("Hermes".into(), true));
                }
            }
            let ink = Ink::new(theme::active(), true);
            let worker = thread::Builder::new()
                .name("bare-serve-ui".into())
                .spawn(move || paint(screen, ink, rx, metrics, start))
                .map_err(|e| e.to_string())?;
            (Some(tx), Some(worker))
        } else {
            if let Some(w) = &warning {
                eprintln!("{w}");
            }
            let mut screen =
                Screen::new(model, bind, opts, lanes, config.api_key.is_some(), warning);
            screen.sampling = config.sampling_defaults;
            if preview {
                screen.quant = "NVFP4 + FP8".into();
            }
            let mut header = format!("  bare serve v{VERSION} · {}", screen.model);
            if screen.path != screen.model {
                header.push_str(&format!(" · {}", screen.path));
            }
            if preview {
                header.push_str(" · preview, no listener");
            }
            println!("{header}");
            if let Some(line) = sampling_line(&screen.sampling) {
                println!("{line}");
            }
            println!("{}", stamp(Duration::ZERO, &plain_step(&screen, Step::Plan)));
            plain = Some(std::cell::RefCell::new(screen));
            (None, None)
        };
        let sender = tx.clone();
        let subscription = startup::observe(verbose, theme::bytes, move |event| {
            let at = start.elapsed();
            if let Some(tx) = &sender {
                let _ = tx.send(Message::Load(event, at));
            } else if let Some(screen) = &plain {
                let mut screen = screen.borrow_mut();
                match event {
                    Event::Step(step) => {
                        screen.update(Event::Step(step), at);
                        println!("{}", stamp(at, &plain_step(&screen, step)));
                    }
                    Event::Projection(edit) => println!("{}", stamp(at, &edit.to_string())),
                    Event::Diagnostic(message) => println!("{}", stamp(at, &message)),
                    event => screen.update(event, at),
                }
            }
        });
        Ok(Self {
            tx,
            worker,
            start,
            _subscription: subscription,
        })
    }

    fn plan(&self, steps: Vec<Step>, lanes: usize) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(Message::Plan(steps, lanes));
        }
    }

    pub(super) fn qwen4(&self, dir: &Path, opts: &qwen4_cli::Qwen4CliOptions) {
        let tokenizer = [
            "tokenizer.json",
            "tiktoken.model",
            "tokenizer-compat/tokenizer.json",
        ]
        .iter()
        .any(|p| dir.join(p).is_file());
        let lanes = if tokenizer { opts.lanes } else { 1 };
        let mut steps = vec![Step::Plan];
        if tokenizer && !opts.no_shortlist && (opts.use_spec || lanes > 1) {
            steps.push(Step::Shortlist);
        }
        steps.push(Step::Weights);
        if !opts.lora_flags.specs.is_empty() {
            steps.push(Step::Adapters);
        }
        if opts.use_spec {
            steps.push(Step::Dflash);
        }
        steps.extend([Step::Graphs, Step::Cache]);
        self.plan(steps, lanes);
    }

    pub(super) fn single_lane(&self, dflash: bool) {
        self.muse(dflash, 1);
    }

    pub(super) fn muse(&self, dflash: bool, lanes: usize) {
        let mut steps = vec![Step::Plan, Step::Weights];
        if dflash {
            steps.push(Step::Dflash);
        }
        steps.push(Step::Cache);
        self.plan(steps, lanes);
    }

    pub(super) fn qwen35(&self, accelerator: &crate::qwen35_cli::Accelerator) {
        use crate::qwen35_cli::Accelerator;
        let mut steps = vec![Step::Plan, Step::Weights];
        match accelerator {
            Accelerator::SoloSpec(_) => steps.push(Step::SoloSpec),
            Accelerator::Dflash2(_) => steps.push(Step::Dflash),
            Accelerator::Mtp(depth) => steps.push(Step::Mtp(*depth)),
            Accelerator::Target => {}
        }
        self.plan(steps, 1);
    }

    pub(super) fn inkling(&self, opts: &EngineOptions, lanes: usize) {
        let mut steps = vec![Step::Plan, Step::Weights];
        if !opts.lora_flags.specs.is_empty() {
            steps.push(Step::Adapters);
        }
        if opts.use_spec {
            match opts.drafter_choice {
                DrafterChoice::Auto | DrafterChoice::Dspark => steps.push(Step::Dspark),
                DrafterChoice::Dflash2(_) => steps.push(Step::Dflash),
                DrafterChoice::SoloSpec(_) => steps.push(Step::SoloSpec),
            }
            steps.push(Step::Graphs);
        }
        steps.push(Step::Cache);
        self.plan(steps, lanes);
    }

    /// Opt-in developer feed. Returns before resolving a model or binding a socket.
    pub(super) fn preview(&self) -> Result<(), String> {
        let steps = vec![
            Step::Plan,
            Step::Shortlist,
            Step::Weights,
            Step::Adapters,
            Step::Dflash,
            Step::Graphs,
            Step::Cache,
        ];
        self.plan(steps.clone(), 2);
        let pause = |ms| {
            if self.tx.is_some() {
                thread::sleep(Duration::from_millis(ms))
            }
        };
        startup::report(Event::Context(262144));
        pause(300);
        for step in steps.into_iter().skip(1) {
            startup::step(step);
            match step {
                Step::Weights => {
                    for i in 1..=12 {
                        pause(200);
                        startup::report(Event::Shards(i, 12));
                    }
                }
                Step::Shortlist => startup::report(Event::Shortlist(65536)),
                Step::Graphs => startup::report(Event::Prefill(1024)),
                Step::Cache => startup::report(Event::CacheBytes(22 << 30)),
                Step::Dflash => startup::diagnostic(String::new, |size| {
                    format!("DFlash2 drafter arena {}", size(819 << 20))
                }),
                _ => {}
            }
            pause(320);
        }
        if let Some(tx) = &self.tx {
            let _ = tx.send(Message::Preview);
            pause(10000);
        } else {
            println!("{}", stamp(self.start.elapsed(), "preview ready"));
        }
        Ok(())
    }
}

impl Drop for Display {
    fn drop(&mut self) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(Message::Stop);
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

// Incremental rendering cannot repair lines scrolled by routine cache hits.
// Only suppress notices that would actually go to the serving terminal.
static DISPLAY_OWNS_STDERR: AtomicBool = AtomicBool::new(false);

pub(super) fn display_owns_stderr() -> bool {
    DISPLAY_OWNS_STDERR.load(Ordering::Relaxed)
}

fn shared_terminal() -> bool {
    if !io::stderr().is_terminal() {
        return false;
    }
    #[cfg(unix)]
    if let (Ok(out), Ok(err)) = (rustix::fs::fstat(io::stdout()), rustix::fs::fstat(io::stderr())) {
        return out.st_rdev == err.st_rdev;
    }
    true
}

struct Terminal {
    #[cfg(target_os = "linux")]
    output: std::fs::File,
    #[cfg(not(target_os = "linux"))]
    output: io::Stdout,
    ink: Ink,
    keyboard: bool,
    signal: Arc<AtomicUsize>,
    inactive: Arc<AtomicBool>,
}

impl Terminal {
    fn start(ink: Ink) -> io::Result<Self> {
        // Reopen rather than dup: changing stdout's own file status flags
        // would also change the shell's terminal and possibly stdin/stderr.
        #[cfg(target_os = "linux")]
        let output = {
            use rustix::fs::{open, Mode, OFlags};
            let flags = OFlags::WRONLY | OFlags::NOCTTY | OFlags::NONBLOCK | OFlags::CLOEXEC;
            std::fs::File::from(open("/proc/self/fd/1", flags, Mode::empty())?)
        };
        #[cfg(not(target_os = "linux"))]
        let output = io::stdout();
        let terminal = Self {
            output,
            ink,
            keyboard: false,
            signal: Arc::new(AtomicUsize::new(0)),
            inactive: Arc::new(AtomicBool::new(false)),
        };
        // The server can outlive an output failure. Unregistering the last
        // signal-hook callback alone would leave the signal ignored.
        for sig in [SIGINT, SIGTERM, SIGHUP, SIGQUIT] {
            signal_hook::flag::register_conditional_default(sig, terminal.inactive.clone())?;
            signal_hook::flag::register_usize(sig, terminal.signal.clone(), sig as usize)?;
        }
        DISPLAY_OWNS_STDERR.store(shared_terminal(), Ordering::Relaxed);
        Ok(terminal)
    }

    fn enable_keyboard(&mut self) {
        if !io::stdin().is_terminal() || std::env::var("TERM").as_deref() == Ok("dumb") {
            return;
        }
        // Both streams must be our controlling terminal, in the foreground.
        // A redirected PTY can pass is_terminal but fail tcgetpgrp.
        #[cfg(unix)]
        {
            let foreground = Ok(rustix::process::getpgrp());
            if rustix::termios::tcgetpgrp(io::stdin()) != foreground
                || rustix::termios::tcgetpgrp(io::stdout()) != foreground
            {
                return;
            }
        }
        self.keyboard = crossterm::terminal::enable_raw_mode().is_ok();
        #[cfg(unix)]
        if self.keyboard && Self::configure_input().is_err() {
            let _ = crossterm::terminal::disable_raw_mode();
            self.keyboard = false;
        }
    }

    #[cfg(unix)]
    fn configure_input() -> io::Result<()> {
        use rustix::termios::{tcgetattr, tcsetattr, LocalModes, OptionalActions, SpecialCodeIndex};

        // Deliver Ctrl+C even inside a partial key sequence. Do not let
        // Ctrl+Z suspend the painter with the terminal still in raw mode.
        let mut mode = tcgetattr(io::stdin())?;
        mode.local_modes.insert(LocalModes::ISIG);
        mode.special_codes[SpecialCodeIndex::VINTR] = 3;
        mode.special_codes[SpecialCodeIndex::VSUSP] = 0;
        // Crossterm can read again without polling after a partial escape
        // sequence. Return to the painter instead of blocking shutdown.
        mode.special_codes[SpecialCodeIndex::VMIN] = 0;
        mode.special_codes[SpecialCodeIndex::VTIME] = 0;
        tcsetattr(io::stdin(), OptionalActions::Now, &mode)?;
        Ok(())
    }

    fn input(&self) -> io::Result<Option<Input>> {
        if !io::stdin().is_terminal() {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        // Crossterm's tty reader skips even buffered events at zero timeout.
        if event::poll(Duration::from_millis(1))? {
            return event::read().map(Some);
        }
        Ok(None)
    }
}

impl Drop for Terminal {
    fn drop(&mut self) {
        DISPLAY_OWNS_STDERR.store(false, Ordering::Relaxed);
        if self.keyboard {
            let _ = crossterm::terminal::disable_raw_mode();
        }
        let _ = write!(self.output, "{}\x1b[?25h\r\n", self.ink.reset());
        let _ = self.output.flush();
        self.inactive.store(true, Ordering::SeqCst);
        let signal = self.signal.load(Ordering::SeqCst);
        if signal != 0 {
            let _ = signal_hook::low_level::emulate_default_handler(signal as i32);
        }
    }
}

fn preview_sample(model: &str, seconds: u64) -> (MonitorSnapshot, u64) {
    let snapshot = MonitorSnapshot {
        instance_id: "preview".into(),
        solospec_loaded: false,
        max_seq_len: None,
        sample_ms: seconds * 1000,
        model: model.into(),
        output_tokens_total: 0,
        prefill_tokens_total: None,
        active_requests: 0,
        queued_requests: 0,
        memory: Some(UnifiedMemory { total_bytes: 130600000000, available_bytes: 69300000000 }),
        gpu_power_mw: None,
        recent_requests: Vec::new(),
    };
    (snapshot, 12)
}

fn paint(
    mut screen: Screen,
    ink: Ink,
    rx: mpsc::Receiver<Message>,
    metrics: mpsc::Receiver<LiveMonitor>,
    start: Instant,
) {
    let Ok(mut terminal) = Terminal::start(ink) else { return };
    let mut dashboard = monitor_cli::Dashboard::embedded(ink);
    let mut monitoring = false;
    let mut source = None;
    let mut display = FrameBuffer::default();
    let mut reveal = Instant::now();
    let mut next_sample = Instant::now();
    let mut settled = false;
    let mut delay = Duration::ZERO;
    loop {
        if terminal.signal.load(Ordering::Relaxed) != 0 {
            break;
        }
        let received = rx.recv_timeout(delay);
        let timed_out = matches!(received, Err(mpsc::RecvTimeoutError::Timeout));
        match received {
            Ok(Message::Load(event, at)) => screen.update(event, at),
            Ok(Message::Plan(steps, lanes)) => {
                screen.steps = steps;
                screen.lanes = lanes;
                if !screen.steps.contains(&Step::Adapters) {
                    screen.adapters.clear();
                }
            }
            Ok(Message::Preview) => {
                screen.live.seconds = 191;
                screen.finish_step(start.elapsed());
                screen.ready = Some(start.elapsed());
                reveal = Instant::now();
                terminal.enable_keyboard();
            }
            Ok(Message::Stop) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
        // Drain all load events before switching to the independent ready channel.
        if screen.ready.is_none() && timed_out {
            if let Ok(s) = metrics.try_recv() {
                source = Some(s);
                screen.finish_step(start.elapsed());
                screen.ready = Some(start.elapsed());
                reveal = Instant::now();
                terminal.enable_keyboard();
            }
        }
        let mut redraw = false;
        // Drain bursts promptly, but bound work per frame under continuous input.
        for _ in 0..256 {
            if !terminal.keyboard {
                break;
            }
            match terminal.input() {
                Ok(Some(Input::Key(key))) if key.kind == KeyEventKind::Press => {
                    if key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL) {
                        terminal.signal.store(SIGINT as usize, Ordering::Relaxed);
                        return;
                    }
                    if key.code == KeyCode::Char('m')
                        || (monitoring && matches!(key.code, KeyCode::Char('q') | KeyCode::Esc))
                    {
                        monitoring = !monitoring;
                        redraw = true;
                    } else if monitoring {
                        redraw |= dashboard.handle_key(key.code);
                    }
                }
                Ok(Some(Input::Resize(..))) => redraw = true,
                Ok(None) => break,
                Err(_) => {
                    let _ = crossterm::terminal::disable_raw_mode();
                    terminal.keyboard = false;
                    monitoring = false;
                    redraw = true;
                }
                _ => {}
            }
        }
        // Always check input before skipping an idle frame.
        if !redraw && (monitoring || (settled && screen.live.active == 0)) && Instant::now() < next_sample {
            continue;
        }
        if screen.ready.is_some() && Instant::now() >= next_sample {
            let (snap, served) = match &source {
                Some(s) => s.sample(&screen.model),
                None => preview_sample(&screen.model, screen.live.seconds + 1),
            };
            screen.live = Live {
                active: snap.active_requests,
                queued: snap.queued_requests,
                served,
                seconds: snap.sample_ms / 1000,
                memory: snap.memory.as_ref().map(|m| (m.total_bytes - m.available_bytes, m.total_bytes)),
            };
            // Keep the graph history warm even while the summary is visible.
            dashboard.update(Ok(snap));
            next_sample = Instant::now() + Duration::from_secs(1);
        }
        let (w, h) = crossterm::terminal::size().unwrap_or((80, 24));
        let (w, h) = (usize::from(w).max(1), usize::from(h).max(1));
        let ink = dashboard.ink;
        if monitoring {
            dashboard.expire();
            let rows = monitor_cli::screen(&dashboard, &screen.bind, w, h);
            if display.draw(&mut terminal.output, rows, ink, w, h).is_err() {
                break;
            }
            delay = Duration::from_millis(80);
            continue;
        }
        let end = w.saturating_sub(LEFT);
        let now = start.elapsed();
        let spin = theme::SPINNER[(now.as_millis() / 80) as usize % theme::SPINNER.len()];
        let mut rows = screen.hero(ink.palette.name, w, h, now, spin);
        if let Some(warning) = &screen.warning {
            rows.push(
                Row::new()
                    .at(LEFT)
                    .text(clip(&clean(warning), end.saturating_sub(LEFT)), WARN),
            );
        }
        if h >= 29 {
            rows.push(Row::new());
        }
        // After ready: hold the finished checklist, slide it away from the
        // top, then reveal the serving view line by line.
        let shown = reveal.elapsed().as_millis() as usize;
        let checklist = screen.ready.is_none() || shown < HOLD_MS + SLIDE_MS * screen.steps.len().max(1) + SLIDE_MS * 2;
        let mut body = if checklist {
            screen.loading(end, now, spin)
        } else {
            screen.details(end, spin, terminal.keyboard)
        };
        for note in &screen.diagnostics {
            let at = body.len().saturating_sub(usize::from(!checklist));
            body.insert(at, Row::new().at(LEFT + 2).text(clip(note, end.saturating_sub(LEFT + 2)), MUTED));
        }
        while rows.len() + body.len() > h {
            if let Some(i) = rows.iter().position(|row| row.width() == 0) {
                rows.remove(i);
            } else if let Some(i) = body.iter().position(|row| row.width() == 0) {
                body.remove(i);
            } else {
                break;
            }
        }
        if rows.len() + body.len() > h && rows.len() > 3 {
            rows = screen.hero(ink.palette.name, w, 0, now, spin);
            if let Some(warning) = &screen.warning {
                rows.push(Row::new().at(LEFT).text(clean(warning), WARN));
            }
        }
        delay = Duration::from_millis(80);
        if screen.ready.is_some() {
            delay = Duration::from_millis(16);
            if checklist {
                let gone = shown.saturating_sub(HOLD_MS).div_ceil(SLIDE_MS);
                body.drain(..gone.min(body.len()));
            } else {
                let since = shown - (HOLD_MS + SLIDE_MS * screen.steps.len().max(1) + SLIDE_MS * 2);
                let count = 1 + since / REVEAL_MS;
                if count < body.len() {
                    body.truncate(count);
                } else {
                    settled = true;
                    delay = Duration::from_millis(if screen.live.active > 0 { 80 } else { 100 });
                }
            }
        }
        rows.extend(body);
        if rows.len() > h {
            let keep = if h >= 4 {
                2 + usize::from(screen.warning.is_some())
            } else {
                1
            };
            let tail = rows.split_off(rows.len().saturating_sub(h.saturating_sub(keep)));
            rows.truncate(keep);
            rows.extend(tail);
        }
        if display.draw(&mut terminal.output, rows, ink, w, h).is_err() {
            break;
        }
    }
}

#[derive(Default)]
struct FrameBuffer {
    previous: Vec<String>,
    size: (usize, usize),
    theme: Option<ThemeName>,
}

impl FrameBuffer {
    fn draw(
        &mut self,
        out: &mut impl Write,
        rows: Vec<Row>,
        ink: Ink,
        w: usize,
        h: usize,
    ) -> io::Result<()> {
        let mut frame = String::new();
        // Blank rows contain only an erase command, identical in both themes.
        if self.size != (w, h) || self.theme != Some(ink.palette.name) {
            frame = format!("{}\x1b[?25l\x1b[H\x1b[2J", ink.base());
            self.size = (w, h);
            self.theme = Some(ink.palette.name);
            self.previous.clear();
        }
        let lines: Vec<_> = rows
            .iter()
            .map(|row| {
                if row.width() >= w {
                    Row::new().text(clip(&row.plain(), w - 1), FG).line(&ink)
                } else {
                    row.line(&ink)
                }
            })
            .collect();
        for (i, line) in lines.iter().enumerate() {
            if self.previous.get(i) != Some(line) {
                frame.push_str(&format!("\x1b[{};1H{line}", i + 1));
            }
        }
        if self.previous.len() > lines.len() {
            frame.push_str(&format!("\x1b[{};1H\x1b[J", lines.len() + 1));
        }
        let last_lines = lines.len();
        self.previous = lines;
        if !frame.is_empty() {
            frame.push_str(&format!("\x1b[{last_lines};1H"));
            // Give a slow reader one frame to catch up. After a partial
            // write, repaint from scratch on the next update.
            let deadline = Instant::now() + Duration::from_millis(50);
            let mut bytes = frame.as_bytes();
            while !bytes.is_empty() {
                match out.write(bytes) {
                    Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
                    Ok(n) => bytes = &bytes[n..],
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        if Instant::now() >= deadline {
                            *self = Self::default();
                            return Ok(());
                        }
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e),
                }
            }
            out.flush()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn cache_diagnostics_respect_the_display_terminal() {
        use rustix::pty::{ioctl_tiocgptpeer, openpt, unlockpt, OpenptFlags};
        use std::io::Read;
        use std::process::{Command, Stdio};

        // Exercise the real stderr in a child, including during startup.
        if std::env::var_os("BARE_TEST_CACHE_TTY").is_some() {
            let pick = bare_model::PrefixPick {
                reuse: 3840, restored_slot: None, evicted_slot: None,
                ssd_restored: false, ssd_spilled: false,
            };
            let terminal = Terminal::start(Ink::plain()).unwrap();
            crate::log_prefix_cache(pick, 4218);
            drop(terminal);
            crate::log_prefix_cache(pick, 4218);
            return;
        }
        for redirect in [false, true] {
            let flags = OpenptFlags::RDWR | OpenptFlags::NOCTTY | OpenptFlags::CLOEXEC;
            let mut master = std::fs::File::from(openpt(flags).unwrap());
            unlockpt(&master).unwrap();
            let slave = ioctl_tiocgptpeer(&master, flags).unwrap();
            let output = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "serve_cli::tests::cache_diagnostics_respect_the_display_terminal", "--nocapture"])
                .env("BARE_TEST_CACHE_TTY", "1")
                .env("TERM", "xterm-256color")
                .stdin(slave.try_clone().unwrap())
                .stderr(if redirect { Stdio::piped() } else { slave.try_clone().unwrap().into() })
                .stdout(slave)
                .output()
                .unwrap();
            assert!(output.status.success());
            let mut bytes = Vec::new();
            // Linux returns EIO after the last slave closes.
            let _ = master.read_to_end(&mut bytes);
            let screen = String::from_utf8_lossy(&bytes);
            let (active, after) = screen.split_once("\x1b[?25h").unwrap();
            assert!(!active.contains("[prefix-cache]"));
            assert_eq!(after.contains("[prefix-cache]"), !redirect);
            let logs = String::from_utf8_lossy(&output.stderr);
            assert_eq!(logs.matches("[prefix-cache]").count(), if redirect { 2 } else { 0 });
        }
    }

    fn fixture() -> Screen {
        let mut screen = Screen::new(
            Path::new("org/Qwen4-35B-A3B"),
            "127.0.0.1:19473",
            &EngineOptions::default(),
            2,
            false,
            None,
        );
        screen.steps = vec![Step::Plan, Step::Weights, Step::Graphs, Step::Cache];
        screen
    }

    #[test]
    #[ignore = "requires the pinned MUSE_GLIMMER_ADAPTER"]
    fn muse_adapter_observed_dashboard() {
        let mut opts = EngineOptions::default();
        let edit = std::env::var_os("MUSE_GLIMMER_ADAPTER").unwrap();
        opts.muse.adapter = Some(edit.clone().into());
        let (tx, rx) = mpsc::channel();
        let subscription = startup::observe(false, theme::bytes, move |event| {
            tx.send(event).unwrap();
        });
        // A file in place of the model directory stops loading at the tokenizer,
        // after adapter validation and before CUDA.
        assert!(
            crate::muse_glimmer_cli::Backend::for_chat(Path::new(&edit), String::new(), &opts)
                .is_err()
        );
        drop(subscription);
        let mut screen = fixture();
        for event in rx {
            screen.update(event, Duration::ZERO);
        }
        let summary = "projection adapter: d7da0ab5a3bc (+2769408 device bytes)";
        let loading = screen.loading(108, Duration::ZERO, "⠋");
        assert_eq!(
            loading
                .iter()
                .filter(|r| r.plain().contains(summary))
                .count(),
            1
        );
    }

    #[test]
    fn muse_adapter_dashboard_shows_only_the_fixed_projection() {
        let mut screen = fixture();
        let render = |s: &Screen| {
            s.details(108, "", true)
                .iter()
                .map(Row::plain)
                .collect::<Vec<_>>()
                .join("\n")
        };
        assert!(render(&screen).contains("● base   default"));
        screen.update(
            Event::Projection(startup::Projection {
                short_id: "d7da0ab5a3bc".into(),
                device_bytes: 2_769_408,
            }),
            Duration::ZERO,
        );
        let ready = render(&screen);
        assert!(ready.contains("● projection d7da0ab5a3bc   fixed"));
        assert!(!ready.contains("base"));
    }

    #[test]
    fn mtp_startup_identifies_depth() {
        let mut screen = fixture();
        screen.update(Event::Step(Step::Mtp(2)), Duration::from_secs(2));
        assert!(screen.spec().contains("MTP depth 2"));
        assert!(plain_step(&screen, Step::Mtp(2)).contains("depth 2"));
        assert!(screen.details(108, "", true).iter().any(|r| r.plain().contains("MTP depth 2")));
    }

    #[test]
    fn solospec_startup_identifies_litetree_without_linear_depth() {
        let mut screen = fixture();
        screen.update(Event::Step(Step::SoloSpec), Duration::from_secs(2));
        assert_eq!(screen.spec(), "SoloSpec spec on");
        assert!(plain_step(&screen, Step::SoloSpec).contains("LiteTree"));
        let details = screen.details(108, "", true);
        assert!(details.iter().any(|r| r.plain().contains("SoloSpec · greedy")));
    }

    #[test]
    fn dark_and_light_heroes_match_the_mockup() {
        let mut s = fixture();
        let t = Duration::from_millis(12400);
        let dark = s.hero(ThemeName::Dark, 96, 34, t, "⠏");
        assert_eq!(dark[0].width(), 0);
        assert!(dark[1]
            .plain()
            .starts_with(&format!("    {}", theme::WORDMARK[0])));
        assert_eq!(dark[1].plain().find("model").map(|i| dark[1].plain()[..i].chars().count()), Some(58));
        assert!(dark[1].plain().ends_with("model    Qwen4-35B-A3B"));
        assert!(dark[3].plain().ends_with("listen   127.0.0.1:19473"));
        assert!(dark[5].plain().contains("/ SERVE"));
        assert!(dark[5].plain().ends_with("status   ⠏ loading · 12.4s"));
        assert!(dark[7].plain().trim_start().starts_with("───"));
        let settings = dark[8].plain();
        assert!(settings.starts_with("   v"), "{settings}");
        assert!(settings.contains("   ·   NVFP4 + BF16   ·   spec off   ·   auto ctx"));
        assert!(settings.ends_with("Run it bare."));
        s.ready = Some(t);
        let light = s.hero(ThemeName::Light, 112, 34, t, "⠏");
        assert!(light[1].plain().contains("B A R E   /   S E R V E"));
        assert!(light[1].plain().ends_with("● ready · 12.4s"));
        assert_eq!(light[1].width(), 109);
        assert!(light[7].plain().ends_with("http://127.0.0.1:19473"));
        assert!(light[9].plain().contains("Engine"));
        assert!(light.last().unwrap().plain().ends_with("Run it bare."));
        for (i, mark) in theme::logo_rows().iter().enumerate() {
            let ink = Ink::test(ThemeName::Light);
            assert!(light[1 + i].line(&ink).contains(&mark.render(&ink)));
        }
    }

    #[test]
    fn compact_and_stacked_heroes_fit() {
        let mut s = fixture();
        s.model = "模型".repeat(64);
        for (w, h) in [(56, 30), (80, 20), (80, 30), (84, 34), (88, 34)] {
            for theme in [ThemeName::Dark, ThemeName::Light] {
                let rows = s.hero(theme, w, h, Duration::ZERO, "⠋");
                assert_eq!(rows.len() == 2, w < 60 || h < 22);
                assert!(rows.iter().all(|r| r.width() <= w - LEFT));
            }
        }
    }

    #[test]
    fn running_done_pending_and_shard_progress() {
        let mut s = fixture();
        s.update(Event::Context(262144), Duration::from_millis(200));
        s.update(Event::Step(Step::Weights), Duration::from_secs(1));
        s.update(Event::Shards(3, 8), Duration::from_secs(2));
        let rows = s.loading(93, Duration::from_secs(3), "⠸");
        assert!(rows[0].plain().contains("LOADING"));
        assert!(rows[0].plain().contains("org/Qwen4-35B-A3B"));
        assert_eq!(rows[1].width(), 0);
        let plan = rows[2].plain();
        assert!(plan.starts_with("   ✓ Config and memory plan"), "{plan}");
        assert_eq!(plan.find("262,144").map(|i| plan[..i].chars().count()), Some(DETAIL));
        assert!(plan.ends_with("1.0s"));
        let weights = rows[3].plain();
        assert!(weights.starts_with("   ⠸ Target weights"));
        assert!(weights.contains("━━") && weights.contains("  38%"), "{weights}");
        assert!(weights.ends_with("2.0s"));
        assert!(rows[4].plain().starts_with("   · CUDA graphs"));
        assert!(rows[5].plain().starts_with("   · Prefix cache"));
        assert!(rows.iter().all(|r| r.width() <= 93));
        s.finish_step(Duration::from_secs(4));
        s.ready = Some(Duration::from_secs(4));
        let done = s.loading(93, Duration::from_secs(4), "⠸");
        assert!(done[2..].iter().all(|r| r.plain().starts_with("   ✓ ")));
    }

    #[test]
    fn ready_has_all_routes_and_live_figures() {
        let mut s = fixture();
        s.adapters.push(("hermes".into(), true));
        s.steps.insert(2, Step::Dflash);
        s.context = Some(262144);
        s.prefill = Some(1024);
        s.shortlist = Some(65536);
        s.quant = "NVFP4 + FP8".into();
        s.cache = Some(22 << 30);
        s.live = Live {
            active: 2,
            queued: 3,
            served: 91,
            seconds: 192,
            memory: Some((57 << 30, 121 << 30)),
        };
        let rows = s.details(93, "⠋", false);
        let lines = rows.iter().map(Row::plain).collect::<Vec<_>>();
        let text = lines.join("\n");
        assert!(lines[0].starts_with("   ENGINE"));
        assert_eq!(lines[0].find("ADAPTERS"), Some(52));
        for expected in [
            "   quant      NVFP4 weights · FP8 dense",
            "   drafter    DFlash2 · spec on · K auto",
            "   context    262,144 tokens",
            "   prefill    1,024-row tier",
            "   shortlist  65,536 tokens",
            "   auth       off · local only",
            "   lanes      2 · RAM cache 22.0 GiB",
            "● hermes   default",
            "○ base",
            "57.0 / 121.0 GiB",
            "  47%",
            "http://127.0.0.1:19473",
            "    OpenAI       /v1/chat/completions   /v1/completions   /v1/models",
            "    Anthropic    /v1/messages   /v1/messages/count_tokens",
            "    Telemetry    /telemetry/v1   /metrics   /health",
            "   bare chat talk      bare monitor watch      bare bench measure      ctrl+c stop",
            "   ⠋ serving      2 active · 3 queued · 91 served · up 3:12",
        ] {
            assert!(text.contains(expected), "{expected}\n{text}");
        }
        assert!(!text.contains("LOADING"));
        assert!(rows.iter().all(|r| r.width() <= 93));
        s.live.active = 0;
        let idle = s.details(60, "⠋", true);
        assert!(idle.iter().any(|r| r.plain().contains("m monitor")));
        assert!(idle.last().unwrap().plain().starts_with("   ● listening    0 active"));
        assert!(idle.iter().all(|r| r.width() <= 60));
    }

    #[test]
    fn sampling_defaults_show_only_when_configured() {
        let mut s = fixture();
        let plain = |s: &Screen, width| {
            s.details(width, "⠋", false).iter().map(Row::plain).collect::<Vec<_>>().join("\n")
        };
        let unset = plain(&s, 93);
        assert!(!unset.contains("sampling") && !unset.contains("penalties"));
        assert_eq!(sampling_line(&s.sampling), None);

        s.sampling = SamplingDefaults {
            temperature: Some(0.2),
            top_p: Some(0.8),
            top_k: Some(8),
            min_p: None,
            presence_penalty: Some(0.0),
            repetition_penalty: Some(1.05),
        };
        let text = plain(&s, 93);
        assert!(text.contains("   sampling   T 0.2 · top-p 0.8 · top-k 8"), "{text}");
        assert!(text.contains("   penalties  presence 0 · repetition 1.05"), "{text}");
        s.sampling.min_p = Some(0.05);
        let text = plain(&s, 93);
        assert!(
            text.contains("   sampling   T 0.2 · top-p 0.8 · top-k 8 · min-p 0.05"),
            "{text}"
        );
        s.sampling.min_p = None;
        for width in [60, 84, 93] {
            assert!(s.details(width, "⠋", false).iter().all(|r| r.width() <= width));
        }
        assert_eq!(
            sampling_line(&s.sampling).unwrap(),
            "  default sampling · T 0.2 · top-p 0.8 · top-k 8 · presence 0 · repetition 1.05"
        );

        s.sampling = SamplingDefaults { top_k: Some(0), ..Default::default() };
        let text = plain(&s, 93);
        assert!(text.contains("   sampling   top-k off"), "{text}");
        assert!(!text.contains("penalties"));
    }

    #[test]
    fn plain_steps_have_relative_timestamps_and_no_escapes() {
        let line = stamp(Duration::from_millis(12400), "Target weights\x1b\r");
        assert_eq!(line, "  [ 12.4s] Target weights");
        let mut s = fixture();
        s.update(Event::Context(262144), Duration::ZERO);
        assert_eq!(plain_step(&s, Step::Plan), "config and memory plan · 262,144 ctx");
        assert_eq!(plain_step(&s, Step::Weights), "target weights · NVFP4 + BF16 dense");
    }

    #[test]
    fn listening_templates_stay_byte_exact_including_qwen3_fallback() {
        let actual: Vec<_> = [include_str!("main.rs"), include_str!("qwen_cli.rs")]
            .into_iter()
            .flat_map(str::lines)
            .map(str::trim)
            .filter_map(|line| line.strip_prefix('"')?.strip_suffix("\","))
            .filter(|line| line.starts_with("bare serve listening on http://"))
            .collect();
        assert_eq!(actual, [
            "bare serve listening on http://{bind} (qwen3_moe, loaded in {:.1} ms, max_seq_len={}, prefix_slots={total}, auth={})",
            "bare serve listening on http://{bind_addr} (qwen4_moe multi-lane, batch_lanes={batch_lanes}, spec={}, shortlist={}, auth={})",
            "bare serve listening on http://{bind_addr} (qwen4_moe, max_seq_len={max_seq_len}, spec={}, shortlist={}, auth={})",
            "bare serve listening on http://{bind_addr} (loaded in {load_ms:.1} ms, batch_lanes={batch_lanes}, paged_kv_pool={} tok ({:.2} GiB), spec={use_spec}, K={}, max_seq_len={eff_max_seq_len}, prefix_slots={prefix_slots}, auth={})",
            "bare serve listening on http://{bind_addr} (loaded in {load_ms:.1} ms, spec={use_spec}, K={}, max_seq_len={eff_max_seq_len}, prefix_slots={prefix_slots}, auth={})",
            "bare serve listening on http://{bind_addr} (qwen3_moe, loaded in {:.1} ms, max_seq_len={}, prefix_slots={total}, auth={})",
        ]);
    }
}
