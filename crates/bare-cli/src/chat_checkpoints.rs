//! Chat-side `.bssd` v2 checkpoint commands for the `bare` CLI.
//!
//! Pure text layer: it parses the `/save`, `/load`, `/checkpoints`, `/verify` and `/unpin`
//! slash commands plus the `--save-checkpoint` / `--restore-checkpoint` run flags, and
//! renders the wire DTOs from [`bare_server::checkpoints`] into readable lines. No HTTP,
//! no filesystem, no GPU: every function here is a plain CPU-only transform.

use bare_server::checkpoints::{
    validate_checkpoint_tag, CheckpointSelectorDto, CheckpointSummaryDto, CheckpointTierDto,
    RestoreCheckpointResponse, SaveCheckpointResponse, VerifyCheckpointResponse,
};

/// Help text for the chat checkpoint commands; every line fits in 86 columns.
pub const CHAT_CHECKPOINT_HELP: &str = r#"Chat checkpoint commands:
  /save [tag] [--tier bitwise|kv|context] [--no-pin]
  /load <id:N|tag> [--min-tier bitwise|kv|context] [--allow-context-fallback]
  /checkpoints
  /verify <id:N|tag>
  /unpin <id:N|tag>
Startup flags:
  --save-checkpoint <tag>            save once after this run
  --restore-checkpoint <id:N|tag>    restore before the first prompt
Defaults: tier=bitwise, min-tier=kv, pin=on. Tiers: bitwise, kv, context."#;

/// Longest help line, shared with the unit test.
#[cfg(test)]
const HELP_LINE_LIMIT: usize = 86;

/// One parsed chat checkpoint command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatCheckpointCmd {
    Save {
        tag: Option<String>,
        tier: CheckpointTierDto,
        pin: bool,
    },
    Load {
        selector: CheckpointSelectorDto,
        min_tier: CheckpointTierDto,
        allow_context_fallback: bool,
    },
    List,
    Verify {
        selector: CheckpointSelectorDto,
    },
    Unpin {
        selector: CheckpointSelectorDto,
    },
}

/// Parses `id:<n>` (decimal, `n >= 1`) into an id selector; any other non-empty string is
/// validated as a tag.
pub fn parse_selector_dto(arg: &str) -> Result<CheckpointSelectorDto, String> {
    if let Some(rest) = arg.strip_prefix("id:") {
        if rest.is_empty() {
            return Err("empty checkpoint id after 'id:'".to_string());
        }
        let id: u64 = rest
            .parse()
            .map_err(|e| format!("invalid checkpoint id '{rest}': {e}"))?;
        if id == 0 {
            return Err("checkpoint id must be >= 1".to_string());
        }
        return Ok(CheckpointSelectorDto::Id(id));
    }
    if arg.is_empty() {
        return Err("empty selector".to_string());
    }
    validate_checkpoint_tag(arg).map_err(|e| e.to_string())?;
    Ok(CheckpointSelectorDto::Tag(arg.to_string()))
}

/// Parses one chat input line; `Ok(None)` means "not a checkpoint command".
pub fn parse_chat_checkpoint_command(line: &str) -> Result<Option<ChatCheckpointCmd>, String> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let mut parts = trimmed.split_whitespace();
    let head = parts.next().unwrap_or("");
    let args: Vec<&str> = parts.collect();
    match head {
        "/save" => {
            let mut tag: Option<String> = None;
            let mut tier = CheckpointTierDto::BitwiseContinuation;
            let mut pin = true;
            let mut i = 0;
            while i < args.len() {
                match args[i] {
                    "--no-pin" => pin = false,
                    "--tier" => {
                        let value = *args.get(i + 1).ok_or("missing value for --tier")?;
                        tier = parse_tier(value)?;
                        i += 1;
                    }
                    other if other.starts_with("--") => {
                        return Err(format!("unknown flag for /save: {other}"));
                    }
                    other => {
                        if tag.is_some() {
                            return Err(format!("/save takes one tag, extra argument: {other}"));
                        }
                        validate_checkpoint_tag(other).map_err(|e| e.to_string())?;
                        tag = Some(other.to_string());
                    }
                }
                i += 1;
            }
            Ok(Some(ChatCheckpointCmd::Save { tag, tier, pin }))
        }
        "/load" => {
            let mut selector: Option<CheckpointSelectorDto> = None;
            let mut min_tier = CheckpointTierDto::KvRestore;
            let mut allow_context_fallback = false;
            let mut i = 0;
            while i < args.len() {
                match args[i] {
                    "--allow-context-fallback" => allow_context_fallback = true,
                    "--min-tier" => {
                        let value = *args.get(i + 1).ok_or("missing value for --min-tier")?;
                        min_tier = parse_tier(value)?;
                        i += 1;
                    }
                    other if other.starts_with("--") => {
                        return Err(format!("unknown flag for /load: {other}"));
                    }
                    other => {
                        if selector.is_some() {
                            return Err(format!("/load takes one selector, extra argument: {other}"));
                        }
                        selector = Some(parse_selector_dto(other)?);
                    }
                }
                i += 1;
            }
            let selector = selector.ok_or("missing selector: /load needs id:<n> or <tag>")?;
            if allow_context_fallback && min_tier == CheckpointTierDto::BitwiseContinuation {
                return Err(
                    "--allow-context-fallback cannot be combined with --min-tier bitwise"
                        .to_string(),
                );
            }
            Ok(Some(ChatCheckpointCmd::Load { selector, min_tier, allow_context_fallback }))
        }
        "/checkpoints" => {
            if !args.is_empty() {
                return Err(format!("/checkpoints takes no arguments, got: {}", args.join(" ")));
            }
            Ok(Some(ChatCheckpointCmd::List))
        }
        "/verify" => Ok(Some(ChatCheckpointCmd::Verify {
            selector: expect_one_selector("/verify", &args)?,
        })),
        "/unpin" => Ok(Some(ChatCheckpointCmd::Unpin {
            selector: expect_one_selector("/unpin", &args)?,
        })),
        _ => Ok(None),
    }
}

/// Validates the two run flags; returns the owned save tag and the restore selector.
// `bare run` flag parsing lands in the follow-up once the Qwen4 and Muse PRs merge.
#[allow(dead_code)]
pub fn parse_run_checkpoint_flags(
    save_checkpoint: Option<&str>,
    restore_checkpoint: Option<&str>,
) -> Result<(Option<String>, Option<CheckpointSelectorDto>), String> {
    let save = match save_checkpoint {
        Some(tag) => {
            validate_checkpoint_tag(tag).map_err(|e| e.to_string())?;
            Some(tag.to_string())
        }
        None => None,
    };
    let restore = match restore_checkpoint {
        Some(selector) => Some(parse_selector_dto(selector)?),
        None => None,
    };
    Ok((save, restore))
}

/// One line per checkpoint, or a single note when the store is empty.
pub fn format_checkpoint_list(items: &[CheckpointSummaryDto]) -> String {
    if items.is_empty() {
        return "No checkpoints found.".to_string();
    }
    let mut lines = Vec::with_capacity(items.len());
    for item in items {
        let parent = match item.parent_id {
            Some(parent) => format!("parent={parent}"),
            None => "root".to_string(),
        };
        let tag = item.tag.as_deref().unwrap_or("-");
        let pin = if item.pinned { "pinned" } else { "unpinned" };
        lines.push(format!(
            "#{} {parent} tag={tag} tier={} tokens={} bytes={} {pin}",
            item.id,
            tier_name(item.tier),
            item.committed_tokens,
            item.stored_bytes
        ));
    }
    lines.join("\n")
}

/// One line for a save result.
pub fn format_save_response(resp: &SaveCheckpointResponse) -> String {
    let ckpt = &resp.checkpoint;
    let tag = match ckpt.tag.as_deref() {
        Some(tag) => format!(" tag={tag}"),
        None => String::new(),
    };
    let pin = if ckpt.pinned { "pinned" } else { "unpinned" };
    format!(
        "Saved checkpoint #{}{} tier={} tokens={} wrote {} bytes ({pin})",
        ckpt.id,
        tag,
        tier_name(ckpt.tier),
        ckpt.committed_tokens,
        resp.written_bytes
    )
}

/// One line for a restore result, including what still needs prefilling.
pub fn format_restore_response(resp: &RestoreCheckpointResponse) -> String {
    format!(
        "Restored checkpoint #{} at tier={} ({} tokens restored, {} to prefill)",
        resp.id,
        tier_name(resp.tier),
        resp.restored_tokens,
        resp.reprefill_tokens
    )
}

/// One line for a verify result; the first integrity failure is shown when invalid.
pub fn format_verify_response(resp: &VerifyCheckpointResponse) -> String {
    if resp.valid {
        format!(
            "Checkpoint #{} is valid ({} pages, {} bytes checked)",
            resp.id, resp.pages_checked, resp.bytes_checked
        )
    } else {
        let reason = resp.error.as_deref().unwrap_or("unknown failure");
        format!("Checkpoint #{} is invalid: {reason}", resp.id)
    }
}

/// One line for an unpin result.
pub fn format_unpin_response(selector: &CheckpointSelectorDto, unpinned: bool) -> String {
    let name = match selector {
        CheckpointSelectorDto::Id(id) => format!("#{id}"),
        CheckpointSelectorDto::Tag(tag) => format!("'{tag}'"),
    };
    if unpinned {
        format!("Unpinned checkpoint {name}")
    } else {
        format!("Checkpoint {name} was not pinned")
    }
}

/// Short tier name used in every rendered line.
fn tier_name(tier: CheckpointTierDto) -> &'static str {
    match tier {
        CheckpointTierDto::BitwiseContinuation => "bitwise",
        CheckpointTierDto::KvRestore => "kv",
        CheckpointTierDto::ContextOnly => "context",
    }
}

/// Accepts the short and the long tier spellings.
fn parse_tier(value: &str) -> Result<CheckpointTierDto, String> {
    match value {
        "bitwise" | "bitwise_continuation" => Ok(CheckpointTierDto::BitwiseContinuation),
        "kv" | "kv_restore" => Ok(CheckpointTierDto::KvRestore),
        "context" | "context_only" => Ok(CheckpointTierDto::ContextOnly),
        other => Err(format!("unknown tier '{other}'; use bitwise, kv or context")),
    }
}

/// Exactly one positional selector for `/verify` and `/unpin`.
fn expect_one_selector(cmd: &str, args: &[&str]) -> Result<CheckpointSelectorDto, String> {
    match args.len() {
        0 => Err(format!("{cmd} needs a selector: id:<n> or <tag>")),
        1 => parse_selector_dto(args[0]),
        n => Err(format!("{cmd} takes one selector argument, got {n}: {}", args.join(" "))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn summary(id: u64, parent: Option<u64>, tag: Option<&str>) -> CheckpointSummaryDto {
        CheckpointSummaryDto {
            id,
            parent_id: parent,
            tag: tag.map(str::to_string),
            tier: CheckpointTierDto::KvRestore,
            created_unix_ms: 1_798_000_000_000,
            committed_tokens: 133,
            stored_bytes: 8192,
            pinned: true,
        }
    }

    #[test]
    fn help_lines_stay_within_86_chars_and_list_all_commands() {
        for line in CHAT_CHECKPOINT_HELP.lines() {
            assert!(
                line.len() <= HELP_LINE_LIMIT,
                "help line is {} chars: {line}",
                line.len()
            );
        }
        for token in [
            "/save",
            "/load",
            "/checkpoints",
            "/verify",
            "/unpin",
            "--save-checkpoint",
            "--restore-checkpoint",
        ] {
            assert!(CHAT_CHECKPOINT_HELP.contains(token), "missing {token} in help");
        }
    }

    #[test]
    fn parse_selector_dto_accepts_decimal_ids_and_valid_tags_and_rejects_bad_inputs() {
        assert_eq!(
            parse_selector_dto("id:7").unwrap(),
            CheckpointSelectorDto::Id(7)
        );
        assert_eq!(
            parse_selector_dto("before-refactor").unwrap(),
            CheckpointSelectorDto::Tag("before-refactor".to_string())
        );
        for bad in ["id:0", "id:", "id:abc", "id:0x10", "id:-1", ""] {
            assert!(parse_selector_dto(bad).is_err(), "expected error for {bad:?}");
        }
        // Tag rules come straight from `validate_checkpoint_tag`.
        assert!(parse_selector_dto("a/b").is_err());
        assert!(parse_selector_dto("..").is_err());
        assert!(parse_selector_dto(&"x".repeat(48)).is_err());
    }

    #[test]
    fn parse_chat_command_ignores_unrelated_slash_commands_and_prefixes() {
        assert_eq!(parse_chat_checkpoint_command("").unwrap(), None);
        assert_eq!(parse_chat_checkpoint_command("   ").unwrap(), None);
        assert_eq!(parse_chat_checkpoint_command("hello").unwrap(), None);
        assert_eq!(parse_chat_checkpoint_command("/savefoo").unwrap(), None);
        assert_eq!(parse_chat_checkpoint_command("/loadx main").unwrap(), None);
        assert_eq!(parse_chat_checkpoint_command("/help").unwrap(), None);
    }

    #[test]
    fn parse_save_command_defaults_and_flags() {
        assert_eq!(
            parse_chat_checkpoint_command("/save").unwrap(),
            Some(ChatCheckpointCmd::Save {
                tag: None,
                tier: CheckpointTierDto::BitwiseContinuation,
                pin: true,
            })
        );
        assert_eq!(
            parse_chat_checkpoint_command("/save main --tier kv --no-pin").unwrap(),
            Some(ChatCheckpointCmd::Save {
                tag: Some("main".to_string()),
                tier: CheckpointTierDto::KvRestore,
                pin: false,
            })
        );
        assert_eq!(
            parse_chat_checkpoint_command("  /save main --tier context_only  ").unwrap(),
            Some(ChatCheckpointCmd::Save {
                tag: Some("main".to_string()),
                tier: CheckpointTierDto::ContextOnly,
                pin: true,
            })
        );
        assert_eq!(
            parse_chat_checkpoint_command("/save --tier bitwise_continuation").unwrap(),
            Some(ChatCheckpointCmd::Save {
                tag: None,
                tier: CheckpointTierDto::BitwiseContinuation,
                pin: true,
            })
        );
        assert!(parse_chat_checkpoint_command("/save a b").is_err());
        assert!(parse_chat_checkpoint_command("/save main --tier nope").is_err());
        assert!(parse_chat_checkpoint_command("/save main --tier").is_err());
        assert!(parse_chat_checkpoint_command("/save main --oops").is_err());
        assert!(parse_chat_checkpoint_command("/save a/b").is_err());
    }

    #[test]
    fn parse_load_command_defaults_and_flags() {
        assert_eq!(
            parse_chat_checkpoint_command("/load main").unwrap(),
            Some(ChatCheckpointCmd::Load {
                selector: CheckpointSelectorDto::Tag("main".to_string()),
                min_tier: CheckpointTierDto::KvRestore,
                allow_context_fallback: false,
            })
        );
        assert_eq!(
            parse_chat_checkpoint_command("/load id:3 --min-tier context --allow-context-fallback")
                .unwrap(),
            Some(ChatCheckpointCmd::Load {
                selector: CheckpointSelectorDto::Id(3),
                min_tier: CheckpointTierDto::ContextOnly,
                allow_context_fallback: true,
            })
        );
        assert!(parse_chat_checkpoint_command("/load").is_err());
        assert!(parse_chat_checkpoint_command("/load id:0").is_err());
        assert!(parse_chat_checkpoint_command("/load a b").is_err());
        assert!(parse_chat_checkpoint_command("/load main --min-tier").is_err());
        assert!(parse_chat_checkpoint_command("/load main --min-tier weird").is_err());
        assert!(parse_chat_checkpoint_command("/load main --no-pin").is_err());
        assert!(parse_chat_checkpoint_command(
            "/load main --min-tier bitwise --allow-context-fallback"
        )
        .is_err());
    }

    #[test]
    fn parse_list_verify_unpin_and_reject_bad_arity_or_flags() {
        assert_eq!(
            parse_chat_checkpoint_command("/checkpoints").unwrap(),
            Some(ChatCheckpointCmd::List)
        );
        assert_eq!(
            parse_chat_checkpoint_command("/verify id:9").unwrap(),
            Some(ChatCheckpointCmd::Verify {
                selector: CheckpointSelectorDto::Id(9),
            })
        );
        assert_eq!(
            parse_chat_checkpoint_command("/unpin main").unwrap(),
            Some(ChatCheckpointCmd::Unpin {
                selector: CheckpointSelectorDto::Tag("main".to_string()),
            })
        );
        assert!(parse_chat_checkpoint_command("/checkpoints extra").is_err());
        assert!(parse_chat_checkpoint_command("/verify").is_err());
        assert!(parse_chat_checkpoint_command("/verify a b").is_err());
        assert!(parse_chat_checkpoint_command("/unpin").is_err());
        assert!(parse_chat_checkpoint_command("/unpin id:0").is_err());
    }

    #[test]
    fn parse_run_checkpoint_flags_validates_save_tag_and_restore_selector() {
        assert_eq!(parse_run_checkpoint_flags(None, None).unwrap(), (None, None));
        assert_eq!(
            parse_run_checkpoint_flags(Some("main"), Some("id:4")).unwrap(),
            (Some("main".to_string()), Some(CheckpointSelectorDto::Id(4)))
        );
        assert_eq!(
            parse_run_checkpoint_flags(None, Some("main")).unwrap(),
            (None, Some(CheckpointSelectorDto::Tag("main".to_string())))
        );
        assert!(parse_run_checkpoint_flags(Some("a/b"), None).is_err());
        assert!(parse_run_checkpoint_flags(Some(""), None).is_err());
        assert!(parse_run_checkpoint_flags(None, Some("id:0")).is_err());
        assert!(parse_run_checkpoint_flags(None, Some("id:xyz")).is_err());
    }

    #[test]
    fn formatters_render_empty_and_populated_responses() {
        assert_eq!(format_checkpoint_list(&[]), "No checkpoints found.");
        let list = format_checkpoint_list(&[
            summary(1, None, Some("main")),
            summary(2, Some(1), None),
        ]);
        let lines: Vec<&str> = list.lines().collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(
            lines[0],
            "#1 root tag=main tier=kv tokens=133 bytes=8192 pinned"
        );
        assert_eq!(
            lines[1],
            "#2 parent=1 tag=- tier=kv tokens=133 bytes=8192 pinned"
        );

        let save = SaveCheckpointResponse {
            checkpoint: summary(3, Some(2), Some("main")),
            written_bytes: 4096,
        };
        assert_eq!(
            format_save_response(&save),
            "Saved checkpoint #3 tag=main tier=kv tokens=133 wrote 4096 bytes (pinned)"
        );

        let restore = RestoreCheckpointResponse {
            id: 3,
            tier: CheckpointTierDto::BitwiseContinuation,
            restored_tokens: 128,
            reprefill_tokens: 5,
        };
        assert_eq!(
            format_restore_response(&restore),
            "Restored checkpoint #3 at tier=bitwise (128 tokens restored, 5 to prefill)"
        );

        let ok = VerifyCheckpointResponse {
            id: 3,
            valid: true,
            pages_checked: 2,
            bytes_checked: 8192,
            error: None,
        };
        assert_eq!(
            format_verify_response(&ok),
            "Checkpoint #3 is valid (2 pages, 8192 bytes checked)"
        );
        let bad = VerifyCheckpointResponse {
            id: 3,
            valid: false,
            pages_checked: 1,
            bytes_checked: 4096,
            error: Some("crc mismatch at page 1".to_string()),
        };
        assert_eq!(
            format_verify_response(&bad),
            "Checkpoint #3 is invalid: crc mismatch at page 1"
        );

        assert_eq!(
            format_unpin_response(&CheckpointSelectorDto::Id(3), true),
            "Unpinned checkpoint #3"
        );
        assert_eq!(
            format_unpin_response(&CheckpointSelectorDto::Tag("main".to_string()), false),
            "Checkpoint 'main' was not pinned"
        );
    }
}
