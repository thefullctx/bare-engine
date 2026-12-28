//! `.bssd` v2 cache subcommands for `bare cache`.
//!
//! Every action is CPU-only and goes through the `ssd_cache` v2 modules: `checkpoints`
//! and the status section are strictly read-only (`inspect_v2_store` never opens or locks
//! `state.lock`), while `verify`, `unpin`, `gc` and `prune-legacy` use the durable
//! [`V2Store`] / prune paths.

use std::io::Write;
use std::path::Path;

use bare_model::prefix_cache::ssd_cache::format::CkptId;
use bare_model::prefix_cache::ssd_cache::inspect_v2::{inspect_v2_store, prune_legacy_bssd};
use bare_model::prefix_cache::ssd_cache::page_state::PageMetaTable;
use bare_model::prefix_cache::ssd_cache::v2_store::{V2Selector, V2Store};

/// CLI-side selector: it owns its tag so the borrowed [`V2Selector`] can be rebuilt on
/// demand without a lifetime dance in the caller.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OwnedSelector {
    Id(u64),
    Tag(String),
}

impl OwnedSelector {
    pub fn as_v2(&self) -> V2Selector<'_> {
        match self {
            Self::Id(id) => V2Selector::Id(CkptId(*id)),
            Self::Tag(tag) => V2Selector::Tag(tag.as_str()),
        }
    }
}

/// Parses `"id:<n>"` (`n >= 1`) as `OwnedSelector::Id(n)`, rejecting `"id:0"` or
/// non-numeric `"id:..."`. Any other non-empty string is parsed as `OwnedSelector::Tag`.
pub fn parse_selector(arg: &str) -> Result<OwnedSelector, String> {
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
        return Ok(OwnedSelector::Id(id));
    }
    if arg.is_empty() {
        return Err("empty selector".to_string());
    }
    Ok(OwnedSelector::Tag(arg.to_string()))
}

/// Strictly read-only v2 store summary appended to `bare cache status` output.
/// Uses `inspect_v2_store` only — NEVER opens or locks `state.lock`.
pub fn write_v2_status_section(dir: &Path, out: &mut impl Write) -> Result<(), String> {
    let status = inspect_v2_store(dir)?;
    let log = if !status.has_pins_log {
        "missing".to_string()
    } else if let Some(reason) = &status.pins_log_error {
        format!("invalid: {reason}")
    } else {
        "present and valid".to_string()
    };
    writeln!(out, "v2 store: {}", dir.display()).map_err(|e| e.to_string())?;
    writeln!(out, "v2 pins.log: {log}").map_err(|e| e.to_string())?;
    writeln!(
        out,
        "v2 segments: {} files, {} bytes",
        status.segment_file_count, status.segment_total_bytes
    )
    .map_err(|e| e.to_string())?;
    writeln!(
        out,
        "v2 manifests: {} files, {} bytes",
        status.ckpt_file_count, status.ckpt_total_bytes
    )
    .map_err(|e| e.to_string())?;
    writeln!(out, "v2 checkpoints: {}", status.checkpoints.len()).map_err(|e| e.to_string())?;
    writeln!(
        out,
        "v2 legacy .bssd entries: {} files, {} bytes",
        status.legacy_bssd.file_count, status.legacy_bssd.total_bytes
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}

/// Returns true when `dir` already contains any `.bssd` v2 store files.
pub fn has_v2_files(dir: &Path) -> bool {
    inspect_v2_store(dir).is_ok_and(|s| {
        s.has_pins_log || s.segment_file_count > 0 || s.ckpt_file_count > 0
    })
}
/// - `"checkpoints"`: read-only via `inspect_v2_store(dir)`; takes 0 extra args.
///   Prints `"No v2 checkpoints found"` when empty, else one readable line per
///   checkpoint (id, parent, tags, tokens, pages, tier, valid/invalid, missing segs).
/// - `"verify"`: expects 1 selector arg (`id:<n>` or `<tag>`). Opens `V2Store::open(dir)`
///   and calls `store.verify(sel.as_v2())`.
/// - `"unpin"`: expects 1 selector arg (`id:<n>` or `<tag>`). Opens `V2Store::open(dir)`,
///   resolves tag via `store.resolve_tag` if `Tag`, calls `store.unpin_checkpoint(id)`.
/// - `"gc"`: expects 0 extra args. Opens `V2Store::open(dir)` and calls
///   `store.gc_unreachable_segments(&mut PageMetaTable::new(0))`.
/// - `"prune-legacy"`: expects 0 extra args. Calls `prune_legacy_bssd(dir)`.
pub fn run_v2_cache_command(
    action: &str,
    args: &[String],
    dir: &Path,
    out: &mut impl Write,
) -> Result<(), String> {
    match action {
        "checkpoints" => {
            expect_no_args(action, args)?;
            let status = inspect_v2_store(dir)?;
            if let Some(reason) = &status.pins_log_error {
                writeln!(out, "v2 pins.log invalid: {reason}").map_err(|e| e.to_string())?;
            }
            if status.checkpoints.is_empty() {
                return writeln!(out, "No v2 checkpoints found").map_err(|e| e.to_string());
            }
            for ckpt in &status.checkpoints {
                let tags = if ckpt.tags.is_empty() {
                    "-".to_string()
                } else {
                    ckpt.tags.join(",")
                };
                let tier = match &ckpt.recorded_tier {
                    Some(tier) => format!("{tier:?}"),
                    None => "none".to_string(),
                };
                let validity = if ckpt.manifest_valid { "valid" } else { "INVALID" };
                writeln!(
                    out,
                    "checkpoint id={} parent={} tags=[{tags}] tokens={} pages={} tier={tier} {validity} missing_segments={}",
                    ckpt.ckpt_id, ckpt.parent_ckpt_id, ckpt.token_count, ckpt.page_count,
                    ckpt.missing_segments
                )
                .map_err(|e| e.to_string())?;
            }
            Ok(())
        }
        "verify" => {
            let selector = expect_one_selector(action, args)?;
            let store = V2Store::open(dir).map_err(|e| e.to_string())?;
            let report = store.verify(selector.as_v2()).map_err(|e| e.to_string())?;
            let state = if report.mutable_state_ok { "ok" } else { "failed" };
            writeln!(
                out,
                "verified checkpoint id={} segments={} pages={} mutable_state={state}",
                report.ckpt_id.0, report.verified_segments, report.verified_pages
            )
            .map_err(|e| e.to_string())
        }
        "unpin" => {
            let selector = expect_one_selector(action, args)?;
            let mut store = V2Store::open(dir).map_err(|e| e.to_string())?;
            let id = match &selector {
                OwnedSelector::Id(id) => CkptId(*id),
                OwnedSelector::Tag(tag) => store
                    .resolve_tag(tag)
                    .map_err(|e| e.to_string())?
                    .ok_or_else(|| format!("no checkpoint is bound to tag '{tag}'"))?,
            };
            store.unpin_checkpoint(id).map_err(|e| e.to_string())?;
            writeln!(out, "unpinned checkpoint id={}", id.0).map_err(|e| e.to_string())
        }
        "gc" => {
            expect_no_args(action, args)?;
            let mut store = V2Store::open(dir).map_err(|e| e.to_string())?;
            let (removed, freed) = store
                .gc_unreachable_segments(&mut PageMetaTable::new(0))
                .map_err(|e| e.to_string())?;
            writeln!(out, "gc removed {removed} segments, freed {freed} bytes")
                .map_err(|e| e.to_string())
        }
        "prune-legacy" => {
            expect_no_args(action, args)?;
            let report = prune_legacy_bssd(dir)?;
            writeln!(
                out,
                "pruned {} legacy .bssd files, freed {} bytes, skipped {} entries",
                report.removed_files, report.freed_bytes, report.skipped_entries
            )
            .map_err(|e| e.to_string())
        }
        other => Err(format!(
            "unknown v2 cache action {other}; use checkpoints, verify, unpin, gc or prune-legacy"
        )),
    }
}

/// Rejects trailing positional arguments for the zero-arg actions.
fn expect_no_args(action: &str, args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Ok(());
    }
    let extra = args.join(" ");
    Err(format!("`bare cache {action}` takes no arguments, got: {extra}"))
}

/// Requires exactly one positional selector argument.
fn expect_one_selector(action: &str, args: &[String]) -> Result<OwnedSelector, String> {
    match args.len() {
        0 => Err(format!("`bare cache {action}` needs a selector: id:<n> or <tag>")),
        1 => parse_selector(&args[0]),
        n => Err(format!(
            "`bare cache {action}` takes one selector argument, got {n}: {}",
            args.join(" ")
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bare_model::prefix_cache::ssd_cache::format::{
        ArchKind, BareCompatSpec, CheckpointManifest, ExecModeWire, GuaranteeTier, KvFormat,
        ManifestPageRef, RngAlgo, SamplerWire, SegmentHeader, SegmentPageEntry, SegUid,
        encode_checkpoint_file, encode_segment_meta,
    };
    use bare_model::prefix_cache::ssd_cache::index::{Checkpoint, PinIndex};
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU32, Ordering};

    const SEG_UID: u128 = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210;

    fn scratch(label: &str) -> PathBuf {
        static SEQ: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "bare-cli-v2-{label}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    fn compat() -> BareCompatSpec {
        BareCompatSpec {
            arch_kind: ArchKind::Qwen4Moe,
            kv_format: KvFormat::Bf16,
            exec_mode: ExecModeWire::Exact,
            quant_flags: 0,
            num_global_layers: 10,
            num_kv_heads: 2,
            head_dim_k: 256,
            head_dim_v: 256,
            page_tokens: 64,
            raw_page_bytes: 4096,
            stored_page_bytes: 4096,
            sm_arch_code: 1210,
            model_fingerprint: [0x11; 16],
            adapter_fp: [0; 16],
            drafter_fp: [0; 16],
            layout_sha256: [0x44; 32],
            runtime_build_sha256: [0x55; 32],
        }
    }

    fn fixture(ckpt_id: u64, compat: &BareCompatSpec) -> (Vec<u8>, Vec<u8>, [u8; 32]) {
        let page0: Vec<u8> = (0..4096usize).map(|i| (i.wrapping_mul(17) ^ 0xA5) as u8).collect();
        let page1: Vec<u8> = (0..4096usize).map(|i| (i.wrapping_mul(31) ^ 0x5A) as u8).collect();
        let entry0 = SegmentPageEntry::new(CkptId(ckpt_id), 0, 64, 0, compat, &page0).unwrap();
        let entry1 = SegmentPageEntry::new(CkptId(ckpt_id), 1, 64, 1, compat, &page1).unwrap();
        let header =
            SegmentHeader { seg_uid: SegUid(SEG_UID), compat: compat.clone(), page_count: 2 };
        let mut seg_bytes = encode_segment_meta(&header, &[entry0.clone(), entry1.clone()]).unwrap();
        seg_bytes.extend_from_slice(&page0);
        seg_bytes.extend_from_slice(&page1);

        let sampler = SamplerWire {
            rng_algo: RngAlgo::SplitMix64,
            rng_state: 0xDEAD_BEEF_CAFE_BABE,
            initial_seed: Some(12345),
            temperature_bits: 0.7f32.to_bits(),
            top_p_bits: 0.9f32.to_bits(),
            top_k: 40,
            presence_penalty_bits: 0.3f32.to_bits(),
            repetition_penalty_bits: 1.2f32.to_bits(),
            prompt_len: 3,
            history_enabled: true,
            prompt_only_tokens: vec![10, 30],
            generated_tokens: vec![20, 40],
        };
        let mutable_state: Vec<u8> =
            (0..5000usize).map(|i| (i.wrapping_mul(13) + 7) as u8).collect();
        let manifest = CheckpointManifest {
            recorded_tier: GuaranteeTier::BitwiseContinuation,
            ckpt_id: CkptId(ckpt_id),
            parent_ckpt_id: None,
            created_unix_ms: 1_798_000_000_000,
            tail_kv_tokens: 5,
            mutable_state_bytes: mutable_state.len() as u64,
            mutable_state_crc32c: bare_model::prefix_cache::ssd_cache::crc::crc32c(&mutable_state),
            compat: compat.clone(),
            page_refs: vec![
                ManifestPageRef {
                    seg_uid: SegUid(SEG_UID),
                    slot_idx: 0,
                    valid_tokens: 64,
                    expected_page_crc32c: entry0.page_crc32c,
                },
                ManifestPageRef {
                    seg_uid: SegUid(SEG_UID),
                    slot_idx: 1,
                    valid_tokens: 64,
                    expected_page_crc32c: entry1.page_crc32c,
                },
            ],
            committed_tokens: (1..=133).collect(),
            sampler: Some(sampler),
        };
        let ckpt_bytes = encode_checkpoint_file(&manifest, &mutable_state).unwrap();
        let sha: [u8; 32] = ckpt_bytes[92..124].try_into().unwrap();
        (seg_bytes, ckpt_bytes, sha)
    }

    fn validate(ckpt_id: u64, path: &Path, expected_sha: &[u8; 32]) -> Result<Vec<u128>, String> {
        let bytes = fs::read(path).map_err(|e| e.to_string())?;
        let (manifest, _state) =
            bare_model::prefix_cache::ssd_cache::format::decode_checkpoint_file(&bytes)
                .map_err(|e| e.to_string())?;
        if manifest.ckpt_id.0 != ckpt_id {
            return Err(format!("ckpt id mismatch: {} != {ckpt_id}", manifest.ckpt_id.0));
        }
        if &bytes[92..124] != expected_sha {
            return Err("manifest_sha256 mismatch against pins.log".to_string());
        }
        Ok(manifest.page_refs.iter().map(|r| r.seg_uid.0).collect())
    }

    /// Builds a real v2 store with one pinned, tagged checkpoint.
    fn build_store(dir: &Path) -> u64 {
        let spec = compat();
        let mut index = PinIndex::open_and_recover(dir, validate).unwrap();
        let ckpt_id = index.allocate_ckpt_id().unwrap();
        let (seg_bytes, ckpt_bytes, sha) = fixture(ckpt_id, &spec);
        index
            .publish_pinned_checkpoint(
                Checkpoint {
                    ckpt_id,
                    parent_ckpt_id: 0,
                    manifest_sha256: sha,
                    created_unix_ms: 1_798_000_000_000,
                },
                Some("main"),
                &ckpt_bytes,
                &[SEG_UID],
                &[(SEG_UID, &seg_bytes)],
            )
            .unwrap();
        drop(index);
        ckpt_id
    }

    fn args(values: &[&str]) -> Vec<String> {
        values.iter().map(|v| (*v).to_string()).collect()
    }

    #[test]
    fn parses_selectors() {
        assert_eq!(parse_selector("id:7").unwrap(), OwnedSelector::Id(7));
        assert_eq!(parse_selector("main").unwrap(), OwnedSelector::Tag("main".to_string()));
        assert!(parse_selector("id:0").is_err());
        assert!(parse_selector("id:").is_err());
        assert!(parse_selector("id:abc").is_err());
        assert!(parse_selector("id:0x10").is_err());
        assert!(parse_selector("id:-1").is_err());
        assert!(parse_selector("").is_err());
    }

    #[test]
    fn selector_borrows_into_v2_selector() {
        match OwnedSelector::Id(9).as_v2() {
            V2Selector::Id(id) => assert_eq!(id.0, 9),
            V2Selector::Tag(_) => panic!("expected an id selector"),
        }
        match OwnedSelector::Tag("main".to_string()).as_v2() {
            V2Selector::Tag(tag) => assert_eq!(tag, "main"),
            V2Selector::Id(_) => panic!("expected a tag selector"),
        }
    }

    #[test]
    fn status_section_summarizes_the_store() {
        let dir = scratch("status");
        build_store(&dir);
        let mut out = Vec::new();
        write_v2_status_section(&dir, &mut out).expect("status section");
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("v2 pins.log: present and valid"), "{text}");
        assert!(text.contains("v2 segments: 1 files"), "{text}");
        assert!(text.contains("v2 manifests: 1 files"), "{text}");
        assert!(text.contains("v2 checkpoints: 1"), "{text}");
        assert!(text.contains("v2 legacy .bssd entries: 0 files"), "{text}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn checkpoints_action_prints_one_line_per_checkpoint() {
        let dir = scratch("checkpoints");
        let ckpt_id = build_store(&dir);
        let mut out = Vec::new();
        run_v2_cache_command("checkpoints", &args(&[]), &dir, &mut out).expect("checkpoints");
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains(&format!("checkpoint id={ckpt_id} parent=0 tags=[main]")), "{text}");
        assert!(text.contains("tokens=133 pages=2"), "{text}");
        assert!(text.contains("tier=BitwiseContinuation valid missing_segments=0"), "{text}");

        // A header-only log: the short note, nothing else.
        let fresh = scratch("checkpoints-fresh");
        drop(PinIndex::open_and_recover(&fresh, validate).unwrap());
        let mut out = Vec::new();
        run_v2_cache_command("checkpoints", &args(&[]), &fresh, &mut out).expect("fresh");
        assert_eq!(String::from_utf8(out).unwrap(), "No v2 checkpoints found\n");

        // A directory without any log also reports the note, plus the reason.
        let empty = scratch("checkpoints-empty");
        fs::create_dir_all(&empty).unwrap();
        let mut out = Vec::new();
        run_v2_cache_command("checkpoints", &args(&[]), &empty, &mut out).expect("empty");
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "v2 pins.log invalid: pins.log is missing\nNo v2 checkpoints found\n"
        );

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&fresh);
        let _ = fs::remove_dir_all(&empty);
    }

    #[test]
    fn verify_and_unpin_use_the_selector() {
        let dir = scratch("verify");
        let ckpt_id = build_store(&dir);

        let mut out = Vec::new();
        run_v2_cache_command("verify", &args(&["id:1"]), &dir, &mut out).expect("verify by id");
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "verified checkpoint id=1 segments=1 pages=2 mutable_state=ok\n"
        );

        let mut out = Vec::new();
        run_v2_cache_command("verify", &args(&["main"]), &dir, &mut out).expect("verify by tag");
        assert!(String::from_utf8(out).unwrap().starts_with("verified checkpoint id="));

        // A missing tag is an error, and the arg count is checked.
        assert!(run_v2_cache_command("verify", &args(&["nope"]), &dir, &mut Vec::new()).is_err());
        assert!(run_v2_cache_command("verify", &args(&[]), &dir, &mut Vec::new()).is_err());
        assert!(run_v2_cache_command("verify", &args(&["a", "b"]), &dir, &mut Vec::new()).is_err());

        let mut out = Vec::new();
        run_v2_cache_command("unpin", &args(&["main"]), &dir, &mut out).expect("unpin by tag");
        assert_eq!(String::from_utf8(out).unwrap(), format!("unpinned checkpoint id={ckpt_id}\n"));

        // The checkpoint is gone: verify now fails and the tag no longer resolves.
        assert!(run_v2_cache_command("verify", &args(&["main"]), &dir, &mut Vec::new()).is_err());
        let mut out = Vec::new();
        run_v2_cache_command("checkpoints", &args(&[]), &dir, &mut out).expect("after unpin");
        assert_eq!(String::from_utf8(out).unwrap(), "No v2 checkpoints found\n");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn gc_and_prune_legacy_report_counts() {
        let dir = scratch("gc");
        build_store(&dir);
        fs::write(dir.join("old.bssd"), b"12345").unwrap();

        let mut out = Vec::new();
        run_v2_cache_command("gc", &args(&[]), &dir, &mut out).expect("gc");
        assert_eq!(String::from_utf8(out).unwrap(), "gc removed 0 segments, freed 0 bytes\n");

        // Everything but the one legacy file is skipped: pins.log, state.lock, seg/,
        // ckpt/, lru/.
        let total_entries = fs::read_dir(&dir).expect("read dir").count();
        let mut out = Vec::new();
        run_v2_cache_command("prune-legacy", &args(&[]), &dir, &mut out).expect("prune");
        assert_eq!(
            String::from_utf8(out).unwrap(),
            format!("pruned 1 legacy .bssd files, freed 5 bytes, skipped {} entries\n", total_entries - 1)
        );
        assert_eq!(total_entries, 6);
        assert!(!dir.join("old.bssd").exists());

        assert!(run_v2_cache_command("gc", &args(&["x"]), &dir, &mut Vec::new()).is_err());
        assert!(
            run_v2_cache_command("prune-legacy", &args(&["x"]), &dir, &mut Vec::new()).is_err()
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn status_and_checkpoints_work_with_live_store_lock_and_missing_log() {
        let empty = scratch("missing-log");
        fs::create_dir_all(&empty).unwrap();
        assert!(!has_v2_files(&empty));
        let mut out = Vec::new();
        write_v2_status_section(&empty, &mut out).expect("missing log status");
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("v2 pins.log: missing"), "{text}");

        let dir = scratch("locked");
        let ckpt_id = build_store(&dir);
        assert!(has_v2_files(&dir));
        let _live = V2Store::open(&dir).expect("hold state.lock");

        let mut out = Vec::new();
        write_v2_status_section(&dir, &mut out).expect("status while locked");
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("v2 pins.log: present and valid"), "{text}");
        assert!(text.contains("v2 checkpoints: 1"), "{text}");

        let mut out = Vec::new();
        run_v2_cache_command("checkpoints", &args(&[]), &dir, &mut out)
            .expect("checkpoints while locked");
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains(&format!("checkpoint id={ckpt_id}")), "{text}");

        drop(_live);
        let _ = fs::remove_dir_all(&empty);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_detects_single_bit_flip_and_gc_reclaims_unpinned_segment() {
        let dir = scratch("bitflip-gc");
        build_store(&dir);
        let seg_path = fs::read_dir(dir.join("seg"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .find(|p| p.extension().and_then(|s| s.to_str()) == Some("bseg"))
            .expect("segment file");
        let mut bytes = fs::read(&seg_path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;
        fs::write(&seg_path, &bytes).unwrap();
        assert!(run_v2_cache_command("verify", &args(&["id:1"]), &dir, &mut Vec::new()).is_err());

        bytes[last] ^= 0x01;
        fs::write(&seg_path, &bytes).unwrap();
        let mut out = Vec::new();
        run_v2_cache_command("verify", &args(&["id:1"]), &dir, &mut out).expect("restored verify");
        assert!(String::from_utf8(out).unwrap().contains("verified checkpoint id=1"));

        let mut out = Vec::new();
        run_v2_cache_command("unpin", &args(&["id:1"]), &dir, &mut out).expect("unpin");
        assert!(seg_path.exists(), "unpin leaves the segment file for gc/reopen");

        let mut out = Vec::new();
        run_v2_cache_command("gc", &args(&[]), &dir, &mut out).expect("gc after unpin");
        let text = String::from_utf8(out).unwrap();
        // `V2Store::open` runs `PinIndex::open_and_recover`, which sweeps unreachable `.bseg`
        // files before `gc_unreachable_segments` runs, so the segment is gone even when
        // `gc_unreachable_segments` itself reports 0.
        assert!(text.starts_with("gc removed "), "{text}");
        assert!(!seg_path.exists(), "gc must reclaim the unpinned segment");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn unknown_action_is_rejected() {
        let dir = scratch("unknown");
        fs::create_dir_all(&dir).unwrap();
        let error = run_v2_cache_command("nope", &args(&[]), &dir, &mut Vec::new()).unwrap_err();
        assert!(error.contains("unknown v2 cache action nope"), "{error}");
        let _ = fs::remove_dir_all(&dir);
    }
}
