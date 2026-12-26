//! BARE terminal housestyle: the dark and light palettes, the saved theme
//! choice, and the helpers every screen (`chat`, `monitor`, `xray`, `bench`, `serve`)
//! uses to paint ANSI text or ratatui styles from one palette.
//!
//! Dark is the default. The theme comes from, in order: the `--theme` flag,
//! `BARE_THEME`, the saved settings file (`bare theme`, `/theme`, `t` in the
//! monitor), and finally dark. `NO_COLOR` / `--no-color` still disable colour.

use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering};

use unicode_width::UnicodeWidthStr;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ThemeName {
    #[default]
    Dark,
    Light,
}

impl ThemeName {
    pub(crate) fn parse(text: &str) -> Option<Self> {
        match text.trim().trim_matches('"').to_ascii_lowercase().as_str() {
            "dark" => Some(Self::Dark),
            "light" => Some(Self::Light),
            _ => None,
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Dark => "dark",
            Self::Light => "light",
        }
    }

    pub(crate) fn palette(self) -> &'static Palette {
        match self {
            Self::Dark => &DARK,
            Self::Light => &LIGHT,
        }
    }

    pub(crate) fn toggled(self) -> Self {
        match self {
            Self::Dark => Self::Light,
            Self::Light => Self::Dark,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Rgb(pub(crate) u8, pub(crate) u8, pub(crate) u8);

/// What a colour is for. Screens pick roles; the palette picks the pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Role {
    /// Screen background.
    Bg,
    /// Main text.
    Fg,
    /// Labels, units, timestamps and secondary text.
    Muted,
    /// Divider lines and empty bar tracks.
    Rule,
    /// Brand, status, throughput and commands.
    Accent,
    /// Shaded strips: section headers and the chat input row.
    Panel,
    /// Queued, stale, cancelled.
    Warn,
    /// Errors.
    Error,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Palette {
    pub(crate) name: ThemeName,
    bg: Rgb,
    fg: Rgb,
    muted: Rgb,
    rule: Rgb,
    accent: Rgb,
    panel: Rgb,
    warn: Rgb,
    error: Rgb,
}

/// Colours taken from the redesign mockups (`Dark-*.ans`).
pub(crate) static DARK: Palette = Palette {
    name: ThemeName::Dark,
    bg: Rgb(14, 15, 17),
    fg: Rgb(244, 244, 241),
    muted: Rgb(157, 165, 175),
    rule: Rgb(57, 62, 69),
    accent: Rgb(34, 211, 238),
    panel: Rgb(27, 30, 35),
    warn: Rgb(245, 184, 61),
    error: Rgb(248, 113, 113),
};

/// Colours taken from the redesign mockups (`Light-*.ans`).
pub(crate) static LIGHT: Palette = Palette {
    name: ThemeName::Light,
    bg: Rgb(244, 244, 241),
    fg: Rgb(18, 22, 26),
    muted: Rgb(86, 97, 107),
    rule: Rgb(198, 202, 202),
    accent: Rgb(8, 141, 167),
    panel: Rgb(228, 231, 230),
    warn: Rgb(161, 92, 7),
    error: Rgb(194, 59, 59),
};

impl Palette {
    pub(crate) fn rgb(&self, role: Role) -> Rgb {
        match role {
            Role::Bg => self.bg,
            Role::Fg => self.fg,
            Role::Muted => self.muted,
            Role::Rule => self.rule,
            Role::Accent => self.accent,
            Role::Panel => self.panel,
            Role::Warn => self.warn,
            Role::Error => self.error,
        }
    }

    /// The ratatui colour for a role at the terminal's colour depth.
    pub(crate) fn tui(&self, role: Role, depth: Depth) -> ratatui::style::Color {
        depth.color(self.rgb(role))
    }
}

/// How many colours the terminal can show.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Depth {
    TrueColor,
    Ansi256,
}

impl Depth {
    /// The nearest ratatui colour that the terminal can show.
    pub(crate) fn color(self, rgb: Rgb) -> ratatui::style::Color {
        match self {
            Self::TrueColor => ratatui::style::Color::Rgb(rgb.0, rgb.1, rgb.2),
            Self::Ansi256 => ratatui::style::Color::Indexed(to_ansi256(rgb)),
        }
    }
}

pub(crate) fn detect_depth() -> Depth {
    depth_from(
        env::var("COLORTERM").ok().as_deref(),
        env::var("TERM").ok().as_deref(),
        env::var("TERM_PROGRAM").ok().as_deref(),
    )
}

/// Most terminals render 24-bit colour, but `COLORTERM` is rarely forwarded
/// over SSH, so only fall back to the 256-colour cube for terminals known to
/// lack it (Apple Terminal, the Linux console, bare `xterm`/`screen`).
fn depth_from(colorterm: Option<&str>, term: Option<&str>, term_program: Option<&str>) -> Depth {
    let colorterm = colorterm.unwrap_or_default().to_ascii_lowercase();
    if colorterm.contains("truecolor") || colorterm.contains("24bit") {
        return Depth::TrueColor;
    }
    if term_program == Some("Apple_Terminal") {
        return Depth::Ansi256;
    }
    match term.unwrap_or_default() {
        "linux" | "vt100" | "vt220" | "xterm" | "screen" | "ansi" => Depth::Ansi256,
        _ => Depth::TrueColor,
    }
}

/// Nearest xterm-256 index: the 6×6×6 cube or the 24-step grey ramp.
pub(crate) fn to_ansi256(Rgb(r, g, b): Rgb) -> u8 {
    const STEPS: [u8; 6] = [0, 95, 135, 175, 215, 255];
    let cube = |v: u8| -> usize {
        STEPS
            .iter()
            .enumerate()
            .min_by_key(|(_, s)| (i32::from(**s) - i32::from(v)).abs())
            .map_or(0, |(i, _)| i)
    };
    let (ci, cj, ck) = (cube(r), cube(g), cube(b));
    let cube_rgb = (STEPS[ci], STEPS[cj], STEPS[ck]);
    let dist = |(a, b2, c): (u8, u8, u8)| {
        let d = |x: u8, y: u8| (i32::from(x) - i32::from(y)).pow(2);
        d(a, r) + d(b2, g) + d(c, b)
    };
    let avg = (u32::from(r) + u32::from(g) + u32::from(b)) / 3;
    let grey_idx = if avg < 8 { 0 } else { ((avg - 8) / 10).min(23) } as u8;
    let grey = 8 + 10 * grey_idx;
    if dist((grey, grey, grey)) < dist(cube_rgb) {
        232 + grey_idx
    } else {
        16 + 36 * ci as u8 + 6 * cj as u8 + ck as u8
    }
}

// ---------------------------------------------------------------------------
// Active theme and the saved setting
// ---------------------------------------------------------------------------

static ACTIVE: AtomicU8 = AtomicU8::new(0);

pub(crate) fn set_active(theme: ThemeName) {
    ACTIVE.store(theme as u8, Ordering::Relaxed);
}

pub(crate) fn active() -> ThemeName {
    match ACTIVE.load(Ordering::Relaxed) {
        1 => ThemeName::Light,
        _ => ThemeName::Dark,
    }
}

/// Where the active theme came from, for `bare theme`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Source {
    Flag,
    Env,
    Saved,
    Default,
}

pub(crate) fn resolve_from(
    flag: Option<ThemeName>,
    env_value: Option<&str>,
    saved: Option<ThemeName>,
) -> (ThemeName, Source) {
    if let Some(theme) = flag {
        return (theme, Source::Flag);
    }
    if let Some(theme) = env_value.and_then(ThemeName::parse) {
        return (theme, Source::Env);
    }
    if let Some(theme) = saved {
        return (theme, Source::Saved);
    }
    (ThemeName::Dark, Source::Default)
}

pub(crate) fn resolve(flag: Option<ThemeName>) -> (ThemeName, Source) {
    let saved = settings_path().and_then(|path| read_saved_theme(&path));
    resolve_from(flag, env::var("BARE_THEME").ok().as_deref(), saved)
}

/// Removes `--theme <dark|light>` (or `--theme=<..>`) from `args` so the
/// per-command parsers never see it.
pub(crate) fn take_theme_flag(args: &mut Vec<String>) -> Result<Option<ThemeName>, String> {
    let mut found = None;
    let mut i = 0;
    while i < args.len() {
        let value = if args[i] == "--theme" {
            let value = args
                .get(i + 1)
                .cloned()
                .ok_or_else(|| String::from("--theme expects dark or light"))?;
            args.drain(i..=i + 1);
            value
        } else if let Some(value) = args[i].strip_prefix("--theme=") {
            let value = value.to_owned();
            args.remove(i);
            value
        } else {
            i += 1;
            continue;
        };
        found = Some(
            ThemeName::parse(&value)
                .ok_or_else(|| format!("--theme expects dark or light, got {value}"))?,
        );
    }
    Ok(found)
}

/// `$XDG_CONFIG_HOME/bare/settings`, else `~/.config/bare/settings`.
pub(crate) fn settings_path() -> Option<PathBuf> {
    settings_path_from(
        env::var_os("XDG_CONFIG_HOME").map(PathBuf::from),
        env::var_os("HOME").map(PathBuf::from),
    )
}

fn settings_path_from(xdg: Option<PathBuf>, home: Option<PathBuf>) -> Option<PathBuf> {
    let base = xdg
        .filter(|path| path.is_absolute())
        .or_else(|| home.filter(|path| !path.as_os_str().is_empty()).map(|home| home.join(".config")))?;
    Some(base.join("bare").join("settings"))
}

/// A missing, unreadable or malformed file reads as "no saved theme".
pub(crate) fn read_saved_theme(path: &Path) -> Option<ThemeName> {
    let text = fs::read_to_string(path).ok()?;
    text.lines().find_map(|line| {
        let line = line.trim();
        if line.starts_with('#') {
            return None;
        }
        let (key, value) = line.split_once('=')?;
        (key.trim() == "theme").then(|| ThemeName::parse(value)).flatten()
    })
}

/// Writes `theme = <name>` into the settings file, keeping any other lines,
/// through a temporary file and a rename so a crash never leaves it half written.
pub(crate) fn write_saved_theme(path: &Path, theme: ThemeName) -> io::Result<()> {
    let existing = fs::read_to_string(path).unwrap_or_default();
    let entry = format!("theme = {}", theme.as_str());
    let mut replaced = false;
    let mut lines: Vec<String> = Vec::new();
    for line in existing.lines() {
        let is_theme = line
            .split_once('=')
            .is_some_and(|(key, _)| !line.trim_start().starts_with('#') && key.trim() == "theme");
        if is_theme {
            if !replaced {
                lines.push(entry.clone());
                replaced = true;
            }
        } else {
            lines.push(line.to_owned());
        }
    }
    if lines.is_empty() {
        lines.push("# bare settings · changed by `bare theme`, /theme in bare chat, and t in bare monitor".into());
    }
    if !replaced {
        lines.push(entry);
    }
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("tmp");
    {
        let mut file = fs::File::create(&tmp)?;
        file.write_all((lines.join("\n") + "\n").as_bytes())?;
        file.sync_all()?;
    }
    fs::rename(&tmp, path)
}

/// Saves the theme for future runs; returns where it was saved.
pub(crate) fn save(theme: ThemeName) -> Result<PathBuf, String> {
    let path = settings_path().ok_or_else(|| String::from("HOME is not set"))?;
    write_saved_theme(&path, theme).map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(path)
}

/// `~/…` for display.
pub(crate) fn tilde(path: &Path) -> String {
    if let Some(home) = env::var_os("HOME").map(PathBuf::from) {
        if let Ok(rest) = path.strip_prefix(&home) {
            return format!("~/{}", rest.display());
        }
    }
    path.display().to_string()
}

// ---------------------------------------------------------------------------
// ANSI painting
// ---------------------------------------------------------------------------

/// Foreground, background and weight for a run of text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Tone {
    pub(crate) fg: Role,
    pub(crate) bg: Role,
    pub(crate) bold: bool,
}

impl Tone {
    pub(crate) const fn new(fg: Role) -> Self {
        Self { fg, bg: Role::Bg, bold: false }
    }

    pub(crate) const fn bold(self) -> Self {
        Self { bold: true, ..self }
    }

    pub(crate) const fn on(self, bg: Role) -> Self {
        Self { bg, ..self }
    }
}

pub(crate) const FG: Tone = Tone::new(Role::Fg);
pub(crate) const STRONG: Tone = Tone::new(Role::Fg).bold();
pub(crate) const MUTED: Tone = Tone::new(Role::Muted);
pub(crate) const RULE: Tone = Tone::new(Role::Rule);
pub(crate) const ACCENT: Tone = Tone::new(Role::Accent);
pub(crate) const ACCENT_BOLD: Tone = Tone::new(Role::Accent).bold();
pub(crate) const WARN: Tone = Tone::new(Role::Warn);
pub(crate) const ERROR: Tone = Tone::new(Role::Error);

/// Paints text with a palette. Every run restores the theme's base style
/// (main text on the theme background) instead of resetting, so the painted
/// background never falls back to the terminal's own between runs.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ink {
    pub(crate) palette: &'static Palette,
    pub(crate) color: bool,
    pub(crate) depth: Depth,
}

impl Ink {
    pub(crate) fn new(theme: ThemeName, color: bool) -> Self {
        Self {
            palette: theme.palette(),
            color,
            depth: if color { detect_depth() } else { Depth::TrueColor },
        }
    }

    /// The same ink at full colour depth (deterministic test screens).
    pub(crate) fn truecolor(self) -> Self {
        Self { depth: Depth::TrueColor, ..self }
    }

    /// No escapes at all (pipes, `NO_COLOR`, tests).
    pub(crate) fn plain() -> Self {
        Self { palette: &DARK, color: false, depth: Depth::TrueColor }
    }

    #[cfg(test)]
    pub(crate) fn test(theme: ThemeName) -> Self {
        Self { palette: theme.palette(), color: true, depth: Depth::TrueColor }
    }

    fn code(&self, role: Role, layer: u8) -> String {
        let rgb = self.palette.rgb(role);
        match self.depth {
            Depth::TrueColor => format!("{layer};2;{};{};{}", rgb.0, rgb.1, rgb.2),
            Depth::Ansi256 => format!("{layer};5;{}", to_ansi256(rgb)),
        }
    }

    /// The SGR escape for a tone (empty without colour).
    pub(crate) fn sgr(&self, tone: Tone) -> String {
        if !self.color {
            return String::new();
        }
        format!(
            "\x1b[{};{};{}m",
            if tone.bold { 1 } else { 22 },
            self.code(tone.fg, 38),
            self.code(tone.bg, 48)
        )
    }

    /// Main text on the theme background.
    pub(crate) fn base(&self) -> String {
        self.sgr(FG)
    }

    pub(crate) fn paint(&self, text: &str, tone: Tone) -> String {
        if !self.color || text.is_empty() {
            return text.to_owned();
        }
        format!("{}{text}{}", self.sgr(tone), self.base())
    }

    /// Fills the rest of the line with the theme background.
    pub(crate) fn eol(&self) -> &'static str {
        if self.color {
            "\x1b[K"
        } else {
            ""
        }
    }

    /// The ratatui style for a tone (only bold without colour).
    pub(crate) fn style(&self, tone: Tone) -> ratatui::style::Style {
        let mut style = ratatui::style::Style::default();
        if self.color {
            style = style
                .fg(self.palette.tui(tone.fg, self.depth))
                .bg(self.palette.tui(tone.bg, self.depth));
        }
        if tone.bold {
            style = style.add_modifier(ratatui::style::Modifier::BOLD);
        }
        style
    }

    /// Hands the terminal back with its own colours.
    pub(crate) fn reset(&self) -> &'static str {
        if self.color {
            "\x1b[0m"
        } else {
            ""
        }
    }
}

// ---------------------------------------------------------------------------
// Rows: positioned, styled text for line-based screens (chat, bench, serve)
// ---------------------------------------------------------------------------

pub(crate) fn width(text: &str) -> usize {
    UnicodeWidthStr::width(text)
}

/// Clips to `max` columns with a trailing `…`.
pub(crate) fn clip(text: &str, max: usize) -> String {
    if width(text) <= max {
        return text.to_owned();
    }
    if max == 0 {
        return String::new();
    }
    let mut out = String::new();
    let mut used = 0;
    for ch in text.chars() {
        let w = unicode_width::UnicodeWidthChar::width(ch).unwrap_or(0);
        if used + w + 1 > max {
            break;
        }
        out.push(ch);
        used += w;
    }
    out.push('…');
    out
}

/// One screen line built from styled spans.
#[derive(Clone, Debug, Default)]
pub(crate) struct Row {
    spans: Vec<(String, Tone)>,
}

impl Row {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn text(mut self, text: impl Into<String>, tone: Tone) -> Self {
        let text = text.into();
        if !text.is_empty() {
            self.spans.push((text, tone));
        }
        self
    }

    /// Spaces in the background colour.
    pub(crate) fn gap(self, n: usize) -> Self {
        self.fill(n, Role::Bg)
    }

    pub(crate) fn fill(self, n: usize, bg: Role) -> Self {
        self.text(" ".repeat(n), FG.on(bg))
    }

    pub(crate) fn width(&self) -> usize {
        self.spans.iter().map(|(text, _)| width(text)).sum()
    }

    /// Pads with background spaces up to column `col` (no-op if already past).
    pub(crate) fn at(self, col: usize) -> Self {
        let w = self.width();
        self.gap(col.saturating_sub(w))
    }

    pub(crate) fn append(mut self, other: Row) -> Self {
        self.spans.extend(other.spans);
        self
    }

    /// Appends `other` so that it ends at column `end` (at least one space apart).
    pub(crate) fn right(self, other: Row, end: usize) -> Self {
        let gap = end.saturating_sub(self.width() + other.width()).max(1);
        self.gap(gap).append(other)
    }

    pub(crate) fn render(&self, ink: &Ink) -> String {
        self.spans.iter().map(|(text, tone)| ink.paint(text, *tone)).collect()
    }

    /// The line as the terminal shows it: painted, then background to the edge.
    pub(crate) fn line(&self, ink: &Ink) -> String {
        format!("{}{}", self.render(ink), ink.eol())
    }

    pub(crate) fn plain(&self) -> String {
        self.spans.iter().map(|(text, _)| text.as_str()).collect()
    }

    /// The row as a ratatui line (full-screen views such as `bare monitor`).
    pub(crate) fn to_line(&self, ink: &Ink) -> ratatui::text::Line<'static> {
        ratatui::text::Line::from(
            self.spans
                .iter()
                .map(|(text, tone)| ratatui::text::Span::styled(text.clone(), ink.style(*tone)))
                .collect::<Vec<_>>(),
        )
    }
}

/// A shaded section strip: bold title on the left, details on the right,
/// spanning columns `left..end`.
pub(crate) fn strip(title: &str, detail: &str, left: usize, end: usize) -> Row {
    let inner = end.saturating_sub(left);
    let title = format!(" {title}");
    let detail = if detail.is_empty() { String::new() } else { format!("{detail} ") };
    let detail = clip(&detail, inner.saturating_sub(width(&title) + 1));
    let gap = inner.saturating_sub(width(&title) + width(&detail));
    Row::new()
        .gap(left)
        .text(title, STRONG.on(Role::Panel))
        .fill(gap, Role::Panel)
        .text(detail, MUTED.on(Role::Panel))
}

/// `━━━━──── ` meter: `cells` wide, filled by `fraction`.
pub(crate) fn meter(fraction: f64, cells: usize) -> Row {
    let fraction = if fraction.is_finite() { fraction.clamp(0.0, 1.0) } else { 0.0 };
    let filled = ((fraction * cells as f64).round() as usize).min(cells);
    Row::new()
        .text("━".repeat(filled), ACCENT)
        .text("━".repeat(cells - filled), RULE)
}

/// 12,345
pub(crate) fn group(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// 859123024 → `819 MiB`, 41.2 GiB, …
pub(crate) fn bytes(n: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = n as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{n} B")
    } else if value >= 100.0 {
        format!("{value:.0} {}", UNITS[unit])
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

/// The block-letter wordmark used by the dark start screens.
pub(crate) const WORDMARK: [&str; 5] = [
    "███████▄  ▄██████▄  ███████▄  ████████",
    "██    ██  ██    ██  ██    ██  ██      ",
    "███████▀  ████████  ███████▀  ██████  ",
    "██    ██  ██    ██  ██  ▀██▄  ██      ",
    "███████▀  ██    ██  ██    ██  ████████",
];

/// The pixel "b" mark (18×18 pixels drawn as 9 rows of half blocks), as in
/// `assets/bare-icon.svg`: a dark tile with a cut corner, a light "b" and an
/// accent bowl.
pub(crate) fn logo_rows() -> Vec<Row> {
    fn pixel(x: usize, y: usize) -> Role {
        if y < 4 && x < 4 - y {
            return Role::Bg;
        }
        if (7..=10).contains(&x) && (10..=13).contains(&y) || x == 11 && (11..=12).contains(&y) {
            return Role::Accent;
        }
        if (5..=6).contains(&x) && (2..=15).contains(&y) {
            return Role::Bg;
        }
        let bowl_end = match y {
            8 | 15 => Some(11),
            9 | 14 => Some(12),
            10..=13 => Some(13),
            _ => None,
        };
        if bowl_end.is_some_and(|end| (5..=end).contains(&x)) {
            return Role::Bg;
        }
        Role::Fg
    }
    (0..9)
        .map(|row| {
            let mut out = Row::new();
            for x in 0..18 {
                let (top, bottom) = (pixel(x, 2 * row), pixel(x, 2 * row + 1));
                out = if top == bottom {
                    out.fill(1, top)
                } else {
                    out.text("▀", Tone::new(top).on(bottom))
                };
            }
            out
        })
        .collect()
}

/// Braille spinner frames shared by chat and serve.
pub(crate) const SPINNER: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flag_beats_env_beats_saved_beats_dark() {
        use ThemeName::*;
        assert_eq!(resolve_from(None, None, None), (Dark, Source::Default));
        assert_eq!(resolve_from(None, None, Some(Light)), (Light, Source::Saved));
        assert_eq!(resolve_from(None, Some("dark"), Some(Light)), (Dark, Source::Env));
        assert_eq!(resolve_from(None, Some("purple"), Some(Light)), (Light, Source::Saved));
        assert_eq!(resolve_from(Some(Light), Some("dark"), Some(Dark)), (Light, Source::Flag));
    }

    #[test]
    fn theme_flag_is_removed_from_command_args() {
        let mut args: Vec<String> = ["--url", "x", "--theme", "light", "--no-stats"].map(String::from).into();
        assert_eq!(take_theme_flag(&mut args), Ok(Some(ThemeName::Light)));
        assert_eq!(args, ["--url", "x", "--no-stats"]);
        let mut args: Vec<String> = vec!["--theme=DARK".into()];
        assert_eq!(take_theme_flag(&mut args), Ok(Some(ThemeName::Dark)));
        assert!(args.is_empty());
        assert!(take_theme_flag(&mut vec!["--theme".into()]).is_err());
        assert!(take_theme_flag(&mut vec!["--theme".into(), "sepia".into()]).is_err());
    }

    #[test]
    fn saved_theme_round_trips_and_keeps_other_lines() {
        let dir = env::temp_dir().join(format!("bare-theme-test-{}", std::process::id()));
        let path = dir.join("nested").join("settings");
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(read_saved_theme(&path), None);
        write_saved_theme(&path, ThemeName::Light).unwrap();
        assert_eq!(read_saved_theme(&path), Some(ThemeName::Light));
        fs::write(&path, "# mine\nfuture = 1\ntheme = light\ntheme = dark\n").unwrap();
        write_saved_theme(&path, ThemeName::Dark).unwrap();
        let text = fs::read_to_string(&path).unwrap();
        assert_eq!(text, "# mine\nfuture = 1\ntheme = dark\n");
        fs::write(&path, "theme = ??\n\u{0}garbage").unwrap();
        assert_eq!(read_saved_theme(&path), None);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn settings_path_prefers_xdg_then_home() {
        let p = settings_path_from(Some("/x".into()), Some("/h".into())).unwrap();
        assert_eq!(p, PathBuf::from("/x/bare/settings"));
        let p = settings_path_from(Some("relative".into()), Some("/h".into())).unwrap();
        assert_eq!(p, PathBuf::from("/h/.config/bare/settings"));
        assert_eq!(settings_path_from(None, None), None);
    }

    #[test]
    fn colour_depth_falls_back_only_for_known_terminals() {
        assert_eq!(depth_from(Some("truecolor"), Some("xterm"), None), Depth::TrueColor);
        assert_eq!(depth_from(None, Some("xterm-256color"), None), Depth::TrueColor);
        assert_eq!(depth_from(None, Some("xterm-256color"), Some("Apple_Terminal")), Depth::Ansi256);
        assert_eq!(depth_from(None, Some("linux"), None), Depth::Ansi256);
        assert_eq!(to_ansi256(Rgb(14, 15, 17)), 232);
        assert_eq!(to_ansi256(Rgb(255, 255, 255)), 231);
    }

    #[test]
    fn paint_restores_the_theme_base_instead_of_resetting() {
        let ink = Ink::test(ThemeName::Dark);
        let text = ink.paint("hi", ACCENT);
        assert_eq!(
            text,
            "\x1b[22;38;2;34;211;238;48;2;14;15;17mhi\x1b[22;38;2;244;244;241;48;2;14;15;17m"
        );
        assert_eq!(Ink::plain().paint("hi", ACCENT), "hi");
        let light = Ink::test(ThemeName::Light).paint("x", STRONG.on(Role::Panel));
        assert!(light.starts_with("\x1b[1;38;2;18;22;26;48;2;228;231;230m"), "{light:?}");
    }

    #[test]
    fn rows_position_and_strip_text() {
        let row = Row::new().gap(3).text("BARE", ACCENT).right(Row::new().text("ok", FG), 12);
        assert_eq!(row.plain(), "   BARE   ok");
        assert_eq!(strip("WORKLOADS", "1 iteration", 2, 30).plain(), "   WORKLOADS      1 iteration ");
        assert_eq!(meter(0.5, 8).plain(), "━━━━━━━━");
        assert_eq!(clip("Qwen4-35B-A3B", 6), "Qwen4…");
        assert_eq!(group(1_048_576), "1,048,576");
        assert_eq!(bytes(859_123_024), "819 MiB");
        assert_eq!(bytes(10_485_760), "10.0 MiB");
    }

    #[test]
    fn logo_is_eighteen_columns_by_nine_rows() {
        let rows = logo_rows();
        assert_eq!(rows.len(), 9);
        assert!(rows.iter().all(|row| row.width() == 18));
    }
}
