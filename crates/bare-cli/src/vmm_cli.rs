//! Pure-CPU parsing and status formatting for CUDA VMM KV slabs.
//!
//! This module intentionally depends only on `std`. It knows nothing about
//! CUDA, `bare_cuda`, or `bare_model`: each command collects its flags in
//! [`VmmFlags`] and applies them through `BARE_DISABLE_VMM`, which the engines
//! read when they allocate KV.

/// Environment variable that disables VMM KV slabs when set to a truthy
/// value (see [`resolve_vmm_mode`]).
pub const BARE_DISABLE_VMM_ENV: &str = "BARE_DISABLE_VMM";

/// Environment variable that asks engines to release unused VMM KV granules
/// on reset when set to a truthy value.
pub const BARE_VMM_SHRINK_ENV: &str = "BARE_VMM_SHRINK";

/// Preference expressed by the CLI flags alone, before the environment
/// is consulted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VmmCliPreference {
    /// No explicit flag: fall back to the environment.
    #[default]
    Auto,
    /// `--vmm-kv` was given.
    ForceEnable,
    /// `--no-vmm-kv` was given.
    ForceDisable,
}

/// Parsed VMM-related CLI flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VmmCliConfig {
    pub preference: VmmCliPreference,
    /// `--vmm-shrink`. Release unused 2 MiB VMM KV granules back to OS on reset.
    pub shrink_on_reset: bool,
}

/// Effective VMM mode after combining CLI preference and environment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VmmEffectiveMode {
    Enabled,
    DisabledByFlag,
    DisabledByEnv,
}

/// Snapshot of VMM KV slab state for display purposes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VmmStatusView {
    pub mode: VmmEffectiveMode,
    pub device_supported: bool,
    pub fallback_eager: bool,
    pub granularity_bytes: usize,
    pub reserved_virtual_bytes: u64,
    pub committed_physical_bytes: u64,
    pub peak_committed_bytes: u64,
}

/// Parse the VMM flags from `args`.
///
/// Accepts `--vmm-kv`, `--no-vmm-kv`, and `--vmm-shrink`. Repeated
/// identical flags are idempotent. Conflicting `--vmm-kv` and
/// `--no-vmm-kv`, unknown flags, and positional arguments are errors.
pub fn parse_vmm_flags(args: &[&str]) -> Result<VmmCliConfig, String> {
    let mut preference = VmmCliPreference::Auto;
    let mut shrink_on_reset = false;
    let mut saw_enable = false;
    let mut saw_disable = false;

    for arg in args {
        match *arg {
            "--vmm-kv" => {
                if saw_disable {
                    return Err(
                        "conflicting flags: --vmm-kv and --no-vmm-kv cannot be used together"
                            .to_string(),
                    );
                }
                saw_enable = true;
                preference = VmmCliPreference::ForceEnable;
            }
            "--no-vmm-kv" => {
                if saw_enable {
                    return Err(
                        "conflicting flags: --vmm-kv and --no-vmm-kv cannot be used together"
                            .to_string(),
                    );
                }
                saw_disable = true;
                preference = VmmCliPreference::ForceDisable;
            }
            "--vmm-shrink" => {
                shrink_on_reset = true;
            }
            _ if arg.starts_with('-') => {
                return Err(format!("unknown flag: {arg}"));
            }
            _ => {
                return Err(format!("unexpected positional argument: {arg}"));
            }
        }
    }

    Ok(VmmCliConfig {
        preference,
        shrink_on_reset,
    })
}

/// Resolve the effective mode from the CLI config and the raw value of
/// `BARE_DISABLE_VMM` (already looked up by the caller, if present).
///
/// An explicit `--vmm-kv` overrides the environment; `--no-vmm-kv`
/// always disables. In `Auto` mode the environment disables VMM only
/// for the truthy spellings `1`, `true`, `yes`, and `on`
/// (case-insensitive, surrounding whitespace ignored).
pub fn resolve_vmm_mode(cfg: &VmmCliConfig, env_value: Option<&str>) -> VmmEffectiveMode {
    match cfg.preference {
        VmmCliPreference::ForceEnable => VmmEffectiveMode::Enabled,
        VmmCliPreference::ForceDisable => VmmEffectiveMode::DisabledByFlag,
        VmmCliPreference::Auto => {
            let disabled = env_value.is_some_and(|value| {
                matches!(
                    value.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on"
                )
            });
            if disabled {
                VmmEffectiveMode::DisabledByEnv
            } else {
                VmmEffectiveMode::Enabled
            }
        }
    }
}

/// Value `BARE_DISABLE_VMM` must take for engines to honour `cfg`, or `None`
/// to leave the environment untouched.
fn vmm_env_override(cfg: &VmmCliConfig) -> Option<&'static str> {
    match cfg.preference {
        VmmCliPreference::Auto => None,
        VmmCliPreference::ForceEnable => Some("0"),
        VmmCliPreference::ForceDisable => Some("1"),
    }
}

/// Value `BARE_VMM_SHRINK` must take for engines to honour `cfg`, or `None`
/// to leave the environment untouched so a pre-set `BARE_VMM_SHRINK=1` still
/// applies on its own.
fn vmm_shrink_env_override(cfg: &VmmCliConfig) -> Option<&'static str> {
    cfg.shrink_on_reset.then_some("1")
}

/// Make `cfg` effective for every engine in this process and return the
/// resulting mode.
///
/// Mutates the process environment, so call it before any engine
/// initialisation or thread spawn.
pub fn apply_vmm_cli_config(cfg: &VmmCliConfig) -> VmmEffectiveMode {
    let env_value = std::env::var(BARE_DISABLE_VMM_ENV).ok();
    let mode = resolve_vmm_mode(cfg, env_value.as_deref());
    if let Some(value) = vmm_env_override(cfg) {
        std::env::set_var(BARE_DISABLE_VMM_ENV, value);
    }
    if let Some(value) = vmm_shrink_env_override(cfg) {
        std::env::set_var(BARE_VMM_SHRINK_ENV, value);
    }
    mode
}

/// VMM flags collected while a command parses its arguments. Conflicts are
/// reported once, by [`VmmFlags::config`].
#[derive(Debug, Clone, Default)]
pub struct VmmFlags {
    seen: Vec<String>,
}

impl VmmFlags {
    /// Record `arg` if it is a VMM flag. Returns whether it was one.
    pub fn parse_flag(&mut self, arg: &str) -> bool {
        let known = matches!(arg, "--vmm-kv" | "--no-vmm-kv" | "--vmm-shrink");
        if known {
            self.seen.push(arg.to_owned());
        }
        known
    }

    pub fn config(&self) -> Result<VmmCliConfig, String> {
        let args: Vec<&str> = self.seen.iter().map(String::as_str).collect();
        parse_vmm_flags(&args)
    }

    /// Validate, then [`apply_vmm_cli_config`].
    pub fn apply(&self) -> Result<VmmEffectiveMode, String> {
        Ok(apply_vmm_cli_config(&self.config()?))
    }
}

/// Format a byte count with binary units: `0 B`, `512 B`, `1.5 KiB`,
/// `2.0 MiB`, `1.00 GiB`.
pub fn format_bytes_human(bytes: u64) -> String {
    const KIB: u64 = 1024;
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * 1024 * 1024;
    if bytes < KIB {
        format!("{bytes} B")
    } else if bytes < MIB {
        format!("{:.1} KiB", bytes as f64 / KIB as f64)
    } else if bytes < GIB {
        format!("{:.1} MiB", bytes as f64 / MIB as f64)
    } else {
        format!("{:.2} GiB", bytes as f64 / GIB as f64)
    }
}

/// Render a single compact `bare diag` line for `view` (no newlines,
/// at most 100 characters).
#[cfg_attr(not(test), allow(dead_code))]
pub fn format_vmm_diag_line(view: &VmmStatusView) -> String {
    match view.mode {
        VmmEffectiveMode::DisabledByFlag => "vmm-kv: disabled (--no-vmm-kv)".to_string(),
        VmmEffectiveMode::DisabledByEnv => "vmm-kv: disabled (BARE_DISABLE_VMM=1)".to_string(),
        VmmEffectiveMode::Enabled => {
            if !view.device_supported {
                "vmm-kv: unsupported device, cuMemAlloc fallback".to_string()
            } else if view.fallback_eager {
                "vmm-kv: fallback to cuMemAlloc (eager)".to_string()
            } else {
                let mut line = "vmm-kv: enabled".to_string();
                if view.granularity_bytes > 0 {
                    line.push_str(&format!(
                        " granule={}",
                        format_bytes_human(view.granularity_bytes as u64)
                    ));
                }
                if view.reserved_virtual_bytes > 0 {
                    line.push_str(&format!(
                        " committed {} / reserved {}",
                        format_bytes_human(view.committed_physical_bytes),
                        format_bytes_human(view.reserved_virtual_bytes)
                    ));
                }
                line
            }
        }
    }
}

/// Render a multi-line `bare inspect` summary for `view`. Each returned
/// line is plain text with no trailing newline.
pub fn format_vmm_inspect_section(view: &VmmStatusView) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    lines.push("VMM KV".to_string());
    lines.push(match view.mode {
        VmmEffectiveMode::Enabled => "  mode: enabled".to_string(),
        VmmEffectiveMode::DisabledByFlag => "  mode: disabled (--no-vmm-kv)".to_string(),
        VmmEffectiveMode::DisabledByEnv => "  mode: disabled (BARE_DISABLE_VMM=1)".to_string(),
    });
    if !view.device_supported {
        lines.push("  status: unsupported device, cuMemAlloc fallback".to_string());
    } else if view.fallback_eager {
        lines.push("  status: fallback to cuMemAlloc (eager)".to_string());
    } else if view.mode == VmmEffectiveMode::Enabled {
        lines.push("  status: active".to_string());
    }
    lines.push(format!(
        "  granularity: {}",
        format_bytes_human(view.granularity_bytes as u64)
    ));
    lines.push(format!(
        "  reserved VA: {}",
        format_bytes_human(view.reserved_virtual_bytes)
    ));
    lines.push(format!(
        "  committed RAM: {}",
        format_bytes_human(view.committed_physical_bytes)
    ));
    lines.push(format!(
        "  peak RAM: {}",
        format_bytes_human(view.peak_committed_bytes)
    ));
    if view.reserved_virtual_bytes > 0 {
        // Clamp so a committed count above the reservation cannot
        // underflow the saved percentage.
        let committed = view
            .committed_physical_bytes
            .min(view.reserved_virtual_bytes);
        let saved_pct = (1.0 - committed as f64 / view.reserved_virtual_bytes as f64) * 100.0;
        lines.push(format!("  saved: {saved_pct:.1}%"));
    }
    lines
}

/// Help text for the VMM flags and environment variable. Every line is
/// at most 86 characters long.
pub fn vmm_help_lines() -> &'static [&'static str] {
    &[
        "    --vmm-kv            Use demand-paged VMM KV, overriding BARE_DISABLE_VMM",
        "    --no-vmm-kv         Allocate KV eagerly with cuMemAlloc instead",
        "    --vmm-shrink        Release unused 2 MiB VMM KV granules back to OS on reset",
        "    BARE_DISABLE_VMM=1  Same as --no-vmm-kv, unless --vmm-kv is given",
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn active_view() -> VmmStatusView {
        VmmStatusView {
            mode: VmmEffectiveMode::Enabled,
            device_supported: true,
            fallback_eager: false,
            granularity_bytes: 2 * 1024 * 1024,
            reserved_virtual_bytes: 4 * 1024 * 1024 * 1024,
            committed_physical_bytes: 1024 * 1024 * 1024,
            peak_committed_bytes: 2 * 1024 * 1024 * 1024,
        }
    }

    #[test]
    fn parse_flags_accepts_valid_and_repeated_flags() {
        assert_eq!(parse_vmm_flags(&[]).unwrap(), VmmCliConfig::default());
        assert_eq!(
            parse_vmm_flags(&["--vmm-kv", "--vmm-kv"]).unwrap(),
            VmmCliConfig {
                preference: VmmCliPreference::ForceEnable,
                shrink_on_reset: false,
            }
        );
        assert_eq!(
            parse_vmm_flags(&["--no-vmm-kv", "--no-vmm-kv"]).unwrap(),
            VmmCliConfig {
                preference: VmmCliPreference::ForceDisable,
                shrink_on_reset: false,
            }
        );
        assert_eq!(
            parse_vmm_flags(&["--vmm-shrink", "--vmm-shrink"]).unwrap(),
            VmmCliConfig {
                preference: VmmCliPreference::Auto,
                shrink_on_reset: true,
            }
        );
        assert_eq!(
            parse_vmm_flags(&["--vmm-kv", "--vmm-shrink"]).unwrap(),
            VmmCliConfig {
                preference: VmmCliPreference::ForceEnable,
                shrink_on_reset: true,
            }
        );
    }

    #[test]
    fn parse_flags_rejects_conflicting_enable_and_disable() {
        for args in [
            &["--vmm-kv", "--no-vmm-kv"][..],
            &["--no-vmm-kv", "--vmm-kv"][..],
            &["--vmm-kv", "--vmm-shrink", "--no-vmm-kv"][..],
        ] {
            let err = parse_vmm_flags(args).unwrap_err();
            assert!(err.contains("--vmm-kv"), "error missing --vmm-kv: {err}");
            assert!(
                err.contains("--no-vmm-kv"),
                "error missing --no-vmm-kv: {err}"
            );
        }
    }

    #[test]
    fn parse_flags_rejects_unknown_flag_and_positional() {
        let err = parse_vmm_flags(&["--bogus"]).unwrap_err();
        assert!(err.contains("--bogus"), "error missing flag: {err}");
        let err = parse_vmm_flags(&["--vmm-kv=1"]).unwrap_err();
        assert!(err.contains("--vmm-kv=1"), "error missing flag: {err}");
        let err = parse_vmm_flags(&["-x"]).unwrap_err();
        assert!(err.contains("-x"), "error missing flag: {err}");
        let err = parse_vmm_flags(&["model.gguf"]).unwrap_err();
        assert!(
            err.contains("model.gguf"),
            "error missing positional: {err}"
        );
        let err = parse_vmm_flags(&["--vmm-kv", "extra"]).unwrap_err();
        assert!(err.contains("extra"), "error missing positional: {err}");
    }

    #[test]
    fn resolve_mode_env_values_and_cli_precedence() {
        let force_enable = VmmCliConfig {
            preference: VmmCliPreference::ForceEnable,
            shrink_on_reset: false,
        };
        // Explicit --vmm-kv overrides BARE_DISABLE_VMM=1.
        assert_eq!(
            resolve_vmm_mode(&force_enable, Some("1")),
            VmmEffectiveMode::Enabled
        );
        assert_eq!(
            resolve_vmm_mode(&force_enable, None),
            VmmEffectiveMode::Enabled
        );

        let force_disable = VmmCliConfig {
            preference: VmmCliPreference::ForceDisable,
            shrink_on_reset: false,
        };
        assert_eq!(
            resolve_vmm_mode(&force_disable, None),
            VmmEffectiveMode::DisabledByFlag
        );
        assert_eq!(
            resolve_vmm_mode(&force_disable, Some("0")),
            VmmEffectiveMode::DisabledByFlag
        );

        let auto = VmmCliConfig::default();
        for value in ["1", "true", "TRUE", " True ", "yes", "YES", "on", "On"] {
            assert_eq!(
                resolve_vmm_mode(&auto, Some(value)),
                VmmEffectiveMode::DisabledByEnv,
                "env value {value:?} should disable"
            );
        }
        for value in [
            None,
            Some(""),
            Some("0"),
            Some("false"),
            Some("no"),
            Some("off"),
            Some("2"),
        ] {
            assert_eq!(
                resolve_vmm_mode(&auto, value),
                VmmEffectiveMode::Enabled,
                "env value {value:?} should not disable"
            );
        }
    }

    #[test]
    fn collected_flags_ignore_other_args_and_report_conflicts() {
        let mut flags = VmmFlags::default();
        assert!(!flags.parse_flag("--port"));
        assert!(!flags.parse_flag("--vmm-kv=1"));
        assert_eq!(flags.config().unwrap(), VmmCliConfig::default());
        assert!(flags.parse_flag("--vmm-shrink"));
        assert!(flags.parse_flag("--no-vmm-kv"));
        assert_eq!(
            flags.config().unwrap(),
            VmmCliConfig {
                preference: VmmCliPreference::ForceDisable,
                shrink_on_reset: true,
            }
        );
        assert!(flags.parse_flag("--vmm-kv"));
        // The conflict is reported before the environment is touched.
        let err = flags.apply().unwrap_err();
        assert!(
            err.contains("--vmm-kv and --no-vmm-kv"),
            "unexpected: {err}"
        );
    }

    #[test]
    fn shrink_env_override_is_set_only_when_requested() {
        let idle = VmmCliConfig::default();
        assert_eq!(vmm_shrink_env_override(&idle), None);
        let shrink = VmmCliConfig {
            shrink_on_reset: true,
            ..VmmCliConfig::default()
        };
        assert_eq!(vmm_shrink_env_override(&shrink), Some("1"));
        assert_eq!(BARE_VMM_SHRINK_ENV, "BARE_VMM_SHRINK");
    }

    #[test]
    fn env_override_makes_engines_agree_with_the_flags() {
        for (preference, expected) in [
            (VmmCliPreference::Auto, None),
            (VmmCliPreference::ForceEnable, Some("0")),
            (VmmCliPreference::ForceDisable, Some("1")),
        ] {
            let cfg = VmmCliConfig {
                preference,
                shrink_on_reset: false,
            };
            let value = vmm_env_override(&cfg);
            assert_eq!(value, expected);
            if value.is_some() {
                assert_eq!(
                    bare_cuda::vmm::parse_vmm_disabled_env(value),
                    resolve_vmm_mode(&cfg, Some("1")) != VmmEffectiveMode::Enabled
                );
            }
        }
    }

    #[test]
    fn format_bytes_human_covers_b_kib_mib_gib() {
        assert_eq!(format_bytes_human(0), "0 B");
        assert_eq!(format_bytes_human(1), "1 B");
        assert_eq!(format_bytes_human(1023), "1023 B");
        assert_eq!(format_bytes_human(1024), "1.0 KiB");
        assert_eq!(format_bytes_human(1536), "1.5 KiB");
        assert_eq!(format_bytes_human(1024 * 1024), "1.0 MiB");
        assert_eq!(format_bytes_human(3 * 1024 * 1024 / 2), "1.5 MiB");
        assert_eq!(format_bytes_human(1024 * 1024 * 1024), "1.00 GiB");
        assert_eq!(format_bytes_human(5 * 1024 * 1024 * 1024 / 2), "2.50 GiB");
    }

    #[test]
    fn format_diag_line_covers_all_states_and_width() {
        let cases: Vec<(VmmStatusView, &[&str])> = vec![
            (
                VmmStatusView {
                    mode: VmmEffectiveMode::DisabledByFlag,
                    ..active_view()
                },
                &["disabled", "--no-vmm-kv"],
            ),
            (
                VmmStatusView {
                    mode: VmmEffectiveMode::DisabledByEnv,
                    ..active_view()
                },
                &["disabled", BARE_DISABLE_VMM_ENV],
            ),
            (
                VmmStatusView {
                    device_supported: false,
                    ..active_view()
                },
                &["unsupported", "cuMemAlloc"],
            ),
            (
                VmmStatusView {
                    fallback_eager: true,
                    ..active_view()
                },
                &["fallback", "cuMemAlloc"],
            ),
            (
                active_view(),
                &[
                    "enabled",
                    "2.0 MiB",
                    "committed",
                    "reserved",
                    "1.00 GiB",
                    "4.00 GiB",
                ],
            ),
        ];
        for (view, needles) in cases {
            let line = format_vmm_diag_line(&view);
            assert!(!line.contains('\n'), "diag line has newline: {line:?}");
            assert!(
                line.len() <= 100,
                "diag line too long ({}): {line:?}",
                line.len()
            );
            for needle in needles {
                assert!(
                    line.contains(needle),
                    "diag line {line:?} missing {needle:?}"
                );
            }
        }

        // Active with no granule or reservation still renders cleanly.
        let bare = VmmStatusView {
            granularity_bytes: 0,
            reserved_virtual_bytes: 0,
            committed_physical_bytes: 0,
            peak_committed_bytes: 0,
            ..active_view()
        };
        let line = format_vmm_diag_line(&bare);
        assert!(
            line.contains("enabled"),
            "diag line missing enabled: {line:?}"
        );
        assert!(line.len() <= 100, "diag line too long: {line:?}");
    }

    #[test]
    fn format_inspect_section_active_and_zero_reserved() {
        let lines = format_vmm_inspect_section(&active_view());
        assert!(
            lines[0].contains("VMM KV"),
            "header missing VMM KV: {:?}",
            lines[0]
        );
        let joined = lines.join("\n");
        for needle in [
            "enabled",
            "granularity",
            "2.0 MiB",
            "reserved VA",
            "4.00 GiB",
            "committed RAM",
            "1.00 GiB",
            "peak RAM",
            "2.00 GiB",
            "saved: 75.0%",
        ] {
            assert!(
                joined.contains(needle),
                "inspect section missing {needle:?}:\n{joined}"
            );
        }
        for line in &lines {
            assert!(!line.ends_with('\n'), "line has trailing newline: {line:?}");
        }

        // Committed above the reservation clamps instead of underflowing.
        let over = VmmStatusView {
            committed_physical_bytes: 8 * 1024 * 1024 * 1024,
            ..active_view()
        };
        assert!(
            format_vmm_inspect_section(&over)
                .join("\n")
                .contains("saved: 0.0%"),
            "over-committed view should clamp saved to 0.0%"
        );

        let zero = VmmStatusView {
            granularity_bytes: 0,
            reserved_virtual_bytes: 0,
            committed_physical_bytes: 0,
            peak_committed_bytes: 0,
            ..active_view()
        };
        let lines = format_vmm_inspect_section(&zero);
        assert!(lines[0].contains("VMM KV"));
        let joined = lines.join("\n");
        assert!(
            !joined.contains("saved:"),
            "zero-reserved view must omit saved:\n{joined}"
        );
        assert!(
            joined.contains("0 B"),
            "zero-reserved view should show 0 B:\n{joined}"
        );
    }

    #[test]
    fn help_lines_fit_within_86_chars_and_cover_flags_and_env() {
        let lines = vmm_help_lines();
        assert!(!lines.is_empty());
        for line in lines {
            assert!(
                line.len() <= 86,
                "help line too long ({}): {line:?}",
                line.len()
            );
        }
        let joined = lines.join("\n");
        for needle in [
            "--vmm-kv",
            "--no-vmm-kv",
            "--vmm-shrink",
            BARE_DISABLE_VMM_ENV,
        ] {
            assert!(
                joined.contains(needle),
                "help missing {needle:?}:\n{joined}"
            );
        }
        assert!(
            joined.contains("BARE_DISABLE_VMM=1"),
            "help missing BARE_DISABLE_VMM=1:\n{joined}"
        );
    }
}
