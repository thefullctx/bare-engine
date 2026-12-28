//! Strictly read-only inspection of a `.bssd` v2 store directory.
//!
//! The v2 store is `<dir>/pins.log` (a sequence of 128-byte frames: one `BPLG` header
//! followed by `BPRC` records), `<dir>/ckpt/<id>.bckpt` (manifest plus mutable state) and
//! `<dir>/seg/<uid>.bseg` (page payloads). This module only reads those files, so it can
//! run next to a live engine: it never creates a directory, never writes a file and never
//! takes `state.lock`.
//!
//! `pins.log` is folded exactly like the writer replays it, so the reported checkpoints
//! are the ones a reopen would consider live. A trailing frame that does not decode is
//! treated as the torn tail of an interrupted append and is not an error, matching
//! [`super::index::PinIndex`] recovery.

use std::collections::{BTreeMap as Map, BTreeSet as Set};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use super::crc::crc32c;
use super::format;
use super::index::{ckpt_filename, seg_filename};

/// Size of one `pins.log` frame.
const FRAME: usize = 128;
const LOG_NAME: &str = "pins.log";
const SEG_DIR: &str = "seg";
const CKPT_DIR: &str = "ckpt";
const LEGACY_EXT: &str = ".bssd";
/// Offset of the 32-byte manifest SHA-256 inside a `.bckpt` fixed header.
const MANIFEST_SHA_OFFSET: usize = 92;
/// Highest legal tag length, shared with the writer.
const MAX_TAG_LEN: usize = 47;

/// One live checkpoint as the durable index and its manifest describe it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct V2CheckpointInfo {
    pub ckpt_id: u64,
    pub parent_ckpt_id: u64,
    pub tags: Vec<String>,
    pub created_unix_ms: u64,
    pub token_count: usize,
    pub page_count: usize,
    pub recorded_tier: Option<super::format::GuaranteeTier>,
    pub manifest_valid: bool,
    pub missing_segments: usize,
}

/// Counters of the pre-v2 single-file entries (`*.bssd`) left in the directory.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LegacyBssdSummary {
    pub file_count: usize,
    pub total_bytes: u64,
}

/// Everything a read-only pass over one store directory can report.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct V2StoreStatus {
    pub dir: PathBuf,
    pub has_pins_log: bool,
    pub pins_log_valid: bool,
    pub pins_log_error: Option<String>,
    pub segment_file_count: usize,
    pub segment_total_bytes: u64,
    pub ckpt_file_count: usize,
    pub ckpt_total_bytes: u64,
    pub checkpoints: Vec<V2CheckpointInfo>,
    pub legacy_bssd: LegacyBssdSummary,
}

/// Report of one [`prune_legacy_bssd`] pass.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LegacyPruneReport {
    pub removed_files: usize,
    pub freed_bytes: u64,
    pub skipped_entries: usize,
}

/// A checkpoint as folded from `pins.log` alone.
#[derive(Debug, Clone, PartialEq, Eq)]
struct LogCkpt {
    parent_ckpt_id: u64,
    created_unix_ms: u64,
    manifest_sha256: [u8; 32],
}

/// A decoded `pins.log` record.
#[derive(Debug, Clone, PartialEq, Eq)]
enum LogRecord {
    Pin(u64, LogCkpt, Option<String>),
    Bind(u64, String),
    Unbind(String),
    Unpin(u64),
    Deleting(u128),
    Deleted(u128),
}

/// Strictly read-only inspection of a `.bssd` v2 directory.
/// MUST NOT create directories, write files, or open/lock `state.lock`.
pub fn inspect_v2_store(dir: &Path) -> Result<V2StoreStatus, String> {
    let meta = fs::metadata(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    if !meta.is_dir() {
        return Err(format!("{} is not a directory", dir.display()));
    }
    let mut status = V2StoreStatus { dir: dir.to_path_buf(), ..V2StoreStatus::default() };

    let log_path = dir.join(LOG_NAME);
    status.has_pins_log = log_path.try_exists().map_err(|e| format!("{}: {e}", log_path.display()))?;
    if let Some(bytes) = read_if_present(&log_path)? {
        match parse_pins_log(&bytes) {
            Ok(parsed) => {
                status.pins_log_valid = true;
                let mut by_ckpt: Map<u64, Vec<String>> = Map::new();
                for (tag, id) in parsed.tags {
                    by_ckpt.entry(id).or_default().push(tag);
                }
                status.checkpoints = parsed
                    .live
                    .iter()
                    .map(|(id, entry)| {
                        checkpoint_info(dir, *id, entry, by_ckpt.remove(id).unwrap_or_default())
                    })
                    .collect();
            }
            Err(reason) => status.pins_log_error = Some(reason),
        }
    } else {
        status.pins_log_error = Some(format!("{LOG_NAME} is missing"));
    }

    let seg_files: Vec<_> = top_level_files(&dir.join(SEG_DIR))
        .into_iter()
        .filter(|(name, _)| name.ends_with(".bseg"))
        .collect();
    let (seg_count, seg_bytes) = sum_files(&seg_files);
    status.segment_file_count = seg_count;
    status.segment_total_bytes = seg_bytes;
    let ckpt_files: Vec<_> = top_level_files(&dir.join(CKPT_DIR))
        .into_iter()
        .filter(|(name, _)| name.ends_with(".bckpt"))
        .collect();
    let (ckpt_count, ckpt_bytes) = sum_files(&ckpt_files);
    status.ckpt_file_count = ckpt_count;
    status.ckpt_total_bytes = ckpt_bytes;

    for (name, len) in top_level_files(dir) {
        if name.ends_with(LEGACY_EXT) {
            status.legacy_bssd.file_count += 1;
            status.legacy_bssd.total_bytes += len;
        }
    }
    Ok(status)
}

/// Deletes ONLY regular `*.bssd` files directly inside `dir` (top level).
/// Skips symlinks, directories, `*.tmp`, `seg/`, `ckpt/`, `pins.log`, `state.lock`,
/// and any `.bckpt` / `.bseg` files. Returns an error only if `dir` does not exist
/// or cannot be read.
pub fn prune_legacy_bssd(dir: &Path) -> Result<LegacyPruneReport, String> {
    let entries = fs::read_dir(dir).map_err(|e| format!("cannot read {}: {e}", dir.display()))?;
    let mut report = LegacyPruneReport::default();
    for entry in entries.flatten() {
        let is_plain_file = entry.file_type().map(|t| t.is_file()).unwrap_or(false);
        let name = entry.file_name().to_string_lossy().into_owned();
        if !is_plain_file || !name.ends_with(LEGACY_EXT) {
            report.skipped_entries += 1;
            continue;
        }
        let len = entry.metadata().map(|m| m.len()).unwrap_or(0);
        match fs::remove_file(entry.path()) {
            Ok(()) => {
                report.removed_files += 1;
                report.freed_bytes += len;
            }
            // A vanished or unreadable entry is not fatal: it is simply counted as skipped.
            Err(_) => report.skipped_entries += 1,
        }
    }
    Ok(report)
}

/// Reads a file when it exists, `None` when it does not.
fn read_if_present(path: &Path) -> Result<Option<Vec<u8>>, String> {
    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Some(bytes))
}

struct ParsedLog {
    live: Map<u64, LogCkpt>,
    tags: Map<String, u64>,
}

/// Folds `pins.log` into the live checkpoint map and 1-to-1 tag map, mirroring the
/// writer's replay rules.
fn parse_pins_log(bytes: &[u8]) -> Result<ParsedLog, String> {
    if bytes.len() < FRAME {
        return Err(format!("{LOG_NAME} is shorter than one {FRAME}-byte frame"));
    }
    let header = &bytes[..FRAME];
    if &header[..4] != b"BPLG" {
        return Err("bad pins.log header magic".to_string());
    }
    if header[4..8] != [2, 0, 0, 0] {
        return Err("unsupported pins.log header version".to_string());
    }
    check_crc(header, "header")?;
    if number(header, 8) == 0 {
        return Err("pins.log header epoch is zero".to_string());
    }
    if header[32..FRAME - 4].iter().any(|&v| v != 0) {
        return Err("pins.log header padding is not zero".to_string());
    }

    let mut seq = number(header, 24);
    let mut live: Map<u64, LogCkpt> = Map::new();
    let mut tags: Map<String, u64> = Map::new();
    let mut deleting: Set<u128> = Set::new();
    let mut deleted: Set<u128> = Set::new();
    let mut pos = FRAME;
    while bytes.len() - pos >= FRAME {
        let frame = &bytes[pos..pos + FRAME];
        let is_last = bytes.len() - pos == FRAME;
        pos += FRAME;
        let record = match decode_record(frame, seq) {
            Ok(record) => record,
            // A torn tail after the last complete frame is normal after an interrupted
            // append, so it ends the log instead of invalidating it.
            Err(_) if is_last => break,
            Err(reason) => return Err(reason),
        };
        fold_record(&mut live, &mut tags, &mut deleting, &mut deleted, record)?;
        seq += 1;
    }
    Ok(ParsedLog { live, tags })
}

/// Applies one record to the folded state, with the same checks as the writer.
fn fold_record(
    live: &mut Map<u64, LogCkpt>,
    tags: &mut Map<String, u64>,
    deleting: &mut Set<u128>,
    deleted: &mut Set<u128>,
    record: LogRecord,
) -> Result<(), String> {
    match record {
        LogRecord::Pin(id, ckpt, tag) => {
            if live.insert(id, ckpt).is_some() {
                return Err("duplicate checkpoint".to_string());
            }
            if let Some(t) = tag {
                tags.insert(t, id);
            }
        }
        LogRecord::Bind(id, tag) => {
            if !live.contains_key(&id) {
                return Err(format!("tag {tag} binds missing checkpoint {id}"));
            }
            tags.insert(tag, id);
        }
        LogRecord::Unbind(tag) => {
            tags.remove(&tag);
        }
        LogRecord::Unpin(id) => {
            if live.remove(&id).is_none() {
                return Err(format!("unpin of missing checkpoint {id}"));
            }
            tags.retain(|_, v| *v != id);
        }
        LogRecord::Deleting(uid) => {
            if deleted.contains(&uid) || !deleting.insert(uid) {
                return Err(format!("invalid deletion of segment {uid}"));
            }
        }
        LogRecord::Deleted(uid) => {
            if !deleting.remove(&uid) {
                return Err(format!("missing deletion intent for segment {uid}"));
            }
            deleted.insert(uid);
        }
    }
    Ok(())
}

/// Decodes one `BPRC` frame that must carry sequence `prev + 1`.
fn decode_record(frame: &[u8], prev: u64) -> Result<LogRecord, String> {
    if &frame[..4] != b"BPRC" {
        return Err("bad pins.log record magic".to_string());
    }
    check_crc(frame, "record")?;
    if frame[5..8] != [0, 0, 0] {
        return Err("nonzero record reserved bytes".to_string());
    }
    if frame[120..124] != [0, 0, 0, 0] {
        return Err("nonzero record padding".to_string());
    }
    if number(frame, 8) != prev + 1 {
        return Err("pins.log sequence gap".to_string());
    }
    let id = number(frame, 16);
    match frame[4] {
        1 if number(frame, 24) < id => {
            let mut manifest_sha256 = [0u8; 32];
            manifest_sha256.copy_from_slice(&frame[32..64]);
            let tag = if frame[72] == 0 {
                require_zeros(&frame[73..120], "tag padding")?;
                None
            } else {
                Some(read_tag(frame, 72)?)
            };
            Ok(LogRecord::Pin(
                id,
                LogCkpt {
                    parent_ckpt_id: number(frame, 24),
                    created_unix_ms: number(frame, 64),
                    manifest_sha256,
                },
                tag,
            ))
        }
        2 if id != 0 => Ok(LogRecord::Bind(id, read_tag(frame, 24)?)),
        3 => Ok(LogRecord::Unbind(read_tag(frame, 16)?)),
        4 if id != 0 => {
            require_zeros(&frame[24..120], "unpin padding")?;
            Ok(LogRecord::Unpin(id))
        }
        5 | 6 => {
            require_zeros(&frame[32..120], "segment padding")?;
            let uid = u128::from_le_bytes(frame[16..32].try_into().unwrap());
            if uid == 0 {
                return Err("zero segment uid".to_string());
            }
            if frame[4] == 5 {
                Ok(LogRecord::Deleting(uid))
            } else {
                Ok(LogRecord::Deleted(uid))
            }
        }
        _ => Err("invalid record type or checkpoint id".to_string()),
    }
}

/// Length-prefixed tag at offset `i`, with the writer's own limits.
fn read_tag(frame: &[u8], i: usize) -> Result<String, String> {
    let len = frame[i] as usize;
    if len == 0 || len > MAX_TAG_LEN {
        return Err(format!("invalid tag length {len}"));
    }
    let end = i + 1 + len;
    require_zeros(&frame[end..120], "tag tail")?;
    let tag = std::str::from_utf8(&frame[i + 1..end])
        .map_err(|_| "tag is not UTF-8".to_string())?;
    if tag.contains(['/', '\0']) || tag.contains("..") || tag.trim() != tag {
        return Err(format!("invalid tag {tag:?}"));
    }
    Ok(tag.to_string())
}

fn check_crc(frame: &[u8], what: &str) -> Result<(), String> {
    let crc = crc32c(&frame[..124]);
    if frame[124..] != crc.to_le_bytes() {
        return Err(format!("pins.log {what} CRC mismatch"));
    }
    Ok(())
}

fn require_zeros(bytes: &[u8], what: &str) -> Result<(), String> {
    if bytes.iter().any(|&v| v != 0) {
        return Err(format!("nonzero {what}"));
    }
    Ok(())
}

fn number(frame: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(frame[i..i + 8].try_into().unwrap())
}

/// Reads only the `.bckpt` header block of one live checkpoint and validates its
/// SHA-256 and padded file length without loading `mutable_state` into memory.
fn checkpoint_info(
    dir: &Path,
    ckpt_id: u64,
    entry: &LogCkpt,
    tags: Vec<String>,
) -> V2CheckpointInfo {
    let mut info = V2CheckpointInfo {
        ckpt_id,
        parent_ckpt_id: entry.parent_ckpt_id,
        tags,
        created_unix_ms: entry.created_unix_ms,
        token_count: 0,
        page_count: 0,
        recorded_tier: None,
        manifest_valid: false,
        missing_segments: 0,
    };
    let path = dir.join(CKPT_DIR).join(ckpt_filename(ckpt_id));
    let Ok(mut file) = File::open(&path) else {
        return info;
    };
    let Ok(file_len) = file.metadata().map(|m| m.len()) else {
        return info;
    };
    let mut block = vec![0u8; format::PAGE_ALIGN];
    if file.read_exact(&mut block).is_err() {
        return info;
    }
    let Ok(header_len) = format::peek_header_block_bytes(&block) else {
        return info;
    };
    if header_len < format::PAGE_ALIGN || header_len as u64 > file_len {
        return info;
    }
    if header_len > format::PAGE_ALIGN {
        block.resize(header_len, 0);
        if file.read_exact(&mut block[format::PAGE_ALIGN..]).is_err() {
            return info;
        }
    }
    let Ok(manifest) = format::decode_checkpoint_header_block(&block) else {
        return info;
    };
    if manifest.ckpt_id.0 != ckpt_id {
        return info;
    }
    let Some(sha) = block.get(MANIFEST_SHA_OFFSET..MANIFEST_SHA_OFFSET + 32) else {
        return info;
    };
    if sha != entry.manifest_sha256 {
        return info;
    }
    let Some(padded_state) = manifest
        .mutable_state_bytes
        .checked_next_multiple_of(format::PAGE_ALIGN as u64)
    else {
        return info;
    };
    if (header_len as u64).checked_add(padded_state) != Some(file_len) {
        return info;
    }
    let seg_dir = dir.join(SEG_DIR);
    let mut seen: Set<u128> = Set::new();
    let mut missing = 0usize;
    for page_ref in &manifest.page_refs {
        if !seen.insert(page_ref.seg_uid.0) {
            continue;
        }
        let present = seg_dir
            .join(seg_filename(page_ref.seg_uid.0))
            .try_exists()
            .unwrap_or(false);
        if !present {
            missing += 1;
        }
    }
    info.token_count = manifest.committed_tokens.len();
    info.page_count = manifest.page_refs.len();
    info.recorded_tier = Some(manifest.recorded_tier);
    info.missing_segments = missing;
    info.manifest_valid = true;
    info
}

/// `(name, len)` of every regular file directly inside `dir`; symlinks are skipped.
fn top_level_files(dir: &Path) -> Vec<(String, u64)> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir(dir) else {
        return out;
    };
    for entry in entries.flatten() {
        if !entry.file_type().map(|t| t.is_file()).unwrap_or(false) {
            continue;
        }
        let len = entry.metadata().map(|m| m.len()).unwrap_or(0);
        out.push((entry.file_name().to_string_lossy().into_owned(), len));
    }
    out
}

fn sum_files(files: &[(String, u64)]) -> (usize, u64) {
    files.iter().fold((0usize, 0u64), |(count, bytes), (_, len)| {
        (count + 1, bytes + len)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::format::{
        ArchKind, BareCompatSpec, CheckpointManifest, CkptId, ExecModeWire, GuaranteeTier,
        KvFormat, ManifestPageRef, RngAlgo, SamplerWire, SegmentHeader, SegmentPageEntry, SegUid,
        encode_checkpoint_file, encode_segment_meta,
    };
    use super::super::index::{Checkpoint, PinIndex};
    use std::sync::atomic::{AtomicU32, Ordering};

    fn scratch(label: &str) -> PathBuf {
        static SEQ: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "bare-bssd-v2-inspect-{label}-{}-{}",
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

    fn fixture(ckpt_id: u64, seg_uid: u128, compat: &BareCompatSpec) -> (Vec<u8>, Vec<u8>, [u8; 32]) {
        let page0: Vec<u8> = (0..4096usize).map(|i| (i.wrapping_mul(17) ^ 0xA5) as u8).collect();
        let page1: Vec<u8> = (0..4096usize).map(|i| (i.wrapping_mul(31) ^ 0x5A) as u8).collect();
        let entry0 =
            SegmentPageEntry::new(CkptId(ckpt_id), 0, 64, 0, compat, &page0).unwrap();
        let entry1 =
            SegmentPageEntry::new(CkptId(ckpt_id), 1, 64, 1, compat, &page1).unwrap();
        let header = SegmentHeader { seg_uid: SegUid(seg_uid), compat: compat.clone(), page_count: 2 };
        let mut seg_bytes =
            encode_segment_meta(&header, &[entry0.clone(), entry1.clone()]).unwrap();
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
            mutable_state_crc32c: crc32c(&mutable_state),
            compat: compat.clone(),
            page_refs: vec![
                ManifestPageRef {
                    seg_uid: SegUid(seg_uid),
                    slot_idx: 0,
                    valid_tokens: 64,
                    expected_page_crc32c: entry0.page_crc32c,
                },
                ManifestPageRef {
                    seg_uid: SegUid(seg_uid),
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

    fn validate(
        ckpt_id: u64,
        path: &Path,
        expected_sha: &[u8; 32],
    ) -> Result<Vec<u128>, String> {
        let bytes = fs::read(path).map_err(|e| e.to_string())?;
        let (manifest, _state) = format::decode_checkpoint_file(&bytes).map_err(|e| e.to_string())?;
        if manifest.ckpt_id.0 != ckpt_id {
            return Err(format!("ckpt id mismatch: {} != {ckpt_id}", manifest.ckpt_id.0));
        }
        if &bytes[92..124] != expected_sha {
            return Err("manifest_sha256 mismatch against pins.log".to_string());
        }
        Ok(manifest.page_refs.iter().map(|r| r.seg_uid.0).collect())
    }

    const SEG_UID: u128 = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210;

    fn build_store(dir: &Path) -> u64 {
        let spec = compat();
        let mut index = PinIndex::open_and_recover(dir, validate).unwrap();
        let ckpt_id = index.allocate_ckpt_id().unwrap();
        let (seg_bytes, ckpt_bytes, sha) = fixture(ckpt_id, SEG_UID, &spec);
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
        index.bind_tag(ckpt_id, "second").unwrap();
        drop(index);
        ckpt_id
    }

    #[test]
    fn inspect_reports_a_published_checkpoint() {
        let dir = scratch("published");
        let ckpt_id = build_store(&dir);
        fs::write(dir.join("legacy.bssd"), b"BARESSD1-legacy").unwrap();

        let status = inspect_v2_store(&dir).expect("inspect");
        assert_eq!(status.dir, dir);
        assert!(status.has_pins_log);
        assert!(status.pins_log_valid);
        assert_eq!(status.pins_log_error, None);
        assert_eq!(status.segment_file_count, 1);
        assert_eq!(status.ckpt_file_count, 1);
        assert!(status.segment_total_bytes > 0);
        assert!(status.ckpt_total_bytes > 0);
        assert_eq!(status.legacy_bssd.file_count, 1);
        assert_eq!(status.legacy_bssd.total_bytes, b"BARESSD1-legacy".len() as u64);

        assert_eq!(status.checkpoints.len(), 1);
        let ckpt = &status.checkpoints[0];
        assert_eq!(ckpt.ckpt_id, ckpt_id);
        assert_eq!(ckpt.parent_ckpt_id, 0);
        assert_eq!(ckpt.tags, vec!["main".to_string(), "second".to_string()]);
        assert_eq!(ckpt.created_unix_ms, 1_798_000_000_000);
        assert_eq!(ckpt.token_count, 133);
        assert_eq!(ckpt.page_count, 2);
        assert_eq!(ckpt.recorded_tier, Some(GuaranteeTier::BitwiseContinuation));
        assert!(ckpt.manifest_valid);
        assert_eq!(ckpt.missing_segments, 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn inspect_counts_missing_segments_and_invalid_manifests() {
        let dir = scratch("missing");
        let ckpt_id = build_store(&dir);

        let seg_path = dir.join(SEG_DIR).join(seg_filename(SEG_UID));
        fs::remove_file(&seg_path).unwrap();
        let status = inspect_v2_store(&dir).expect("inspect after seg removal");
        assert_eq!(status.segment_file_count, 0);
        assert_eq!(status.checkpoints[0].missing_segments, 1);
        assert!(status.checkpoints[0].manifest_valid);

        fs::write(dir.join(CKPT_DIR).join(ckpt_filename(ckpt_id)), b"junk").unwrap();
        let status = inspect_v2_store(&dir).expect("inspect after ckpt damage");
        assert!(!status.checkpoints[0].manifest_valid);
        assert_eq!(status.checkpoints[0].token_count, 0);
        assert_eq!(status.checkpoints[0].page_count, 0);
        assert_eq!(status.checkpoints[0].recorded_tier, None);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn inspect_reports_log_problems_without_failing() {
        let dir = scratch("log");
        let ckpt_id = build_store(&dir);
        // One more record so that a removed middle frame is not the last frame.
        let mut index = PinIndex::open_and_recover(&dir, validate).unwrap();
        index.unbind_tag("main").unwrap();
        drop(index);
        let log = dir.join(LOG_NAME);
        let bytes = fs::read(&log).unwrap();
        assert_eq!(bytes.len(), 4 * FRAME);

        // A torn tail after the last complete frame is tolerated.
        let torn = scratch("torn");
        fs::create_dir_all(&torn).unwrap();
        fs::write(torn.join(LOG_NAME), [&bytes[..], &[0, 1, 2]].concat()).unwrap();
        let status = inspect_v2_store(&torn).expect("inspect torn log");
        assert!(status.pins_log_valid);
        assert_eq!(status.checkpoints.len(), 1);
        assert_eq!(status.checkpoints[0].tags, vec!["second".to_string()]);

        // A dropped middle frame breaks the sequence.
        let mut gapped = bytes.clone();
        gapped.splice(FRAME..2 * FRAME, []);
        fs::write(&log, &gapped).unwrap();
        let status = inspect_v2_store(&dir).expect("inspect gapped log");
        assert!(!status.pins_log_valid);
        assert_eq!(status.pins_log_error.as_deref(), Some("pins.log sequence gap"));
        assert!(status.checkpoints.is_empty());

        // A damaged byte is reported through the frame CRC.
        let mut damaged = bytes.clone();
        damaged[FRAME + 8] = 9;
        fs::write(&log, &damaged).unwrap();
        let status = inspect_v2_store(&dir).expect("inspect damaged log");
        assert!(!status.pins_log_valid);
        assert_eq!(status.pins_log_error.as_deref(), Some("pins.log record CRC mismatch"));
        assert_eq!(status.ckpt_file_count, 1);
        assert_eq!(ckpt_id, 1);

        // No log at all.
        let empty = scratch("empty");
        fs::create_dir_all(&empty).unwrap();
        let status = inspect_v2_store(&empty).expect("inspect empty dir");
        assert!(!status.has_pins_log);
        assert!(!status.pins_log_valid);
        assert_eq!(status.pins_log_error.as_deref(), Some("pins.log is missing"));

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&torn);
        let _ = fs::remove_dir_all(&empty);
    }

    #[test]
    fn inspect_fails_only_for_a_missing_directory() {
        let dir = scratch("nodir");
        assert!(inspect_v2_store(&dir).is_err());
        fs::create_dir_all(&dir).unwrap();
        assert!(inspect_v2_store(&dir).is_ok());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn prune_removes_only_top_level_bssd_files() {
        let dir = scratch("prune");
        fs::create_dir_all(dir.join(SEG_DIR)).unwrap();
        fs::create_dir_all(dir.join(CKPT_DIR)).unwrap();
        fs::write(dir.join("a.bssd"), b"12345").unwrap();
        fs::write(dir.join("b.bssd"), b"67").unwrap();
        fs::write(dir.join("c.tmp"), b"tmp").unwrap();
        fs::write(dir.join("d.bckpt"), b"ck").unwrap();
        fs::write(dir.join("e.bseg"), b"sg").unwrap();
        fs::write(dir.join("pins.log"), b"log").unwrap();
        fs::write(dir.join("state.lock"), b"").unwrap();
        let link = dir.join("f.bssd");
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(dir.join("a.bssd"), &link).unwrap();

        let report = prune_legacy_bssd(&dir).expect("prune");
        assert_eq!(report.removed_files, 2);
        assert_eq!(report.freed_bytes, 7);
        // c.tmp, d.bckpt, e.bseg, pins.log, state.lock, the symlink and the two dirs.
        assert_eq!(report.skipped_entries, 8);
        assert!(!dir.join("a.bssd").exists() && !dir.join("b.bssd").exists());
        assert!(dir.join("c.tmp").exists());
        assert!(dir.join("pins.log").exists());
        assert!(dir.join(SEG_DIR).exists() && dir.join(CKPT_DIR).exists());

        // A second pass is a no-op.
        let again = prune_legacy_bssd(&dir).expect("prune again");
        assert_eq!(again.removed_files, 0);
        assert_eq!(again.freed_bytes, 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn prune_errors_only_for_an_unreadable_directory() {
        let dir = scratch("prune-missing");
        assert!(prune_legacy_bssd(&dir).is_err());
        fs::create_dir_all(&dir).unwrap();
        assert_eq!(prune_legacy_bssd(&dir).expect("prune empty"), LegacyPruneReport::default());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn inspect_rebinds_tags_ignores_tmp_and_works_under_store_lock() {
        let dir = scratch("rebind-lock");
        let spec = compat();
        let mut index = PinIndex::open_and_recover(&dir, validate).unwrap();
        let id1 = index.allocate_ckpt_id().unwrap();
        let (seg_bytes, ckpt1_bytes, sha1) = fixture(id1, SEG_UID, &spec);
        index
            .publish_pinned_checkpoint(
                Checkpoint {
                    ckpt_id: id1,
                    parent_ckpt_id: 0,
                    manifest_sha256: sha1,
                    created_unix_ms: 1_798_000_000_000,
                },
                Some("latest"),
                &ckpt1_bytes,
                &[SEG_UID],
                &[(SEG_UID, &seg_bytes)],
            )
            .unwrap();
        let id2 = index.allocate_ckpt_id().unwrap();
        let (_, ckpt2_bytes, sha2) = fixture(id2, SEG_UID, &spec);
        index
            .publish_pinned_checkpoint(
                Checkpoint {
                    ckpt_id: id2,
                    parent_ckpt_id: id1,
                    manifest_sha256: sha2,
                    created_unix_ms: 1_798_000_000_001,
                },
                Some("latest"),
                &ckpt2_bytes,
                &[SEG_UID],
                &[],
            )
            .unwrap();
        drop(index);

        fs::write(dir.join(SEG_DIR).join("partial.bseg.tmp"), b"wip-seg").unwrap();
        fs::write(dir.join(CKPT_DIR).join("partial.bckpt.tmp"), b"wip-ckpt").unwrap();

        let _held = super::super::lock::StoreLock::acquire_exclusive(&dir).expect("hold lock");
        let status = inspect_v2_store(&dir).expect("inspect while StoreLock is held");
        assert!(status.pins_log_valid);
        assert_eq!(status.segment_file_count, 1);
        assert_eq!(status.ckpt_file_count, 2);
        assert_eq!(status.checkpoints.len(), 2);
        assert!(status.checkpoints[0].tags.is_empty());
        assert_eq!(status.checkpoints[1].tags, vec!["latest".to_string()]);
        assert!(status.checkpoints[0].manifest_valid);
        assert!(status.checkpoints[1].manifest_valid);
        drop(_held);

        let _ = fs::remove_dir_all(&dir);
    }
}
