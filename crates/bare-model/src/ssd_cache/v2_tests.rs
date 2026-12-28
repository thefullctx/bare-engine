//! Cross-module CPU integration tests exercising `crc`, `lock`, `page_state`,
//! `format`, `index`, and `sampling` snapshot helpers together.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use super::crc::crc32c;
use super::format::{
    decode_checkpoint_file, decode_segment_meta, encode_checkpoint_file, encode_segment_meta,
    evaluate_compatibility, ArchKind, BareCompatSpec, CheckpointManifest, CkptId, ExecModeWire,
    FormatError, GuaranteeTier, KvFormat, ManifestPageRef, RngAlgo, SamplerWire, SegUid,
    SegmentHeader, SegmentPageEntry, quant_flags, SEG_PAYLOAD_OFFSET,
};
use super::index::{ckpt_filename, seg_filename, Checkpoint, IndexError, PinIndex};
use super::page_state::{PageBackingState, PageMetaTable, PageStateError};

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        static SEQ: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "bare-bssd-v2-e2e-{label}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn sample_compat() -> BareCompatSpec {
    BareCompatSpec {
        arch_kind: ArchKind::Qwen4Moe,
        kv_format: KvFormat::Bf16,
        exec_mode: ExecModeWire::Exact,
        quant_flags: quant_flags::FP8_DENSE | quant_flags::W4A4_EXPERTS | quant_flags::HAS_DRAFTER,
        num_global_layers: 10,
        num_kv_heads: 2,
        head_dim_k: 256,
        head_dim_v: 256,
        page_tokens: 64,
        raw_page_bytes: 4096,
        stored_page_bytes: 4096,
        sm_arch_code: 1210,
        model_fingerprint: [0x11; 16],
        adapter_fp: [0x22; 16],
        drafter_fp: [0x33; 16],
        layout_sha256: [0x44; 32],
        runtime_build_sha256: [0x55; 32],
    }
}

fn validate_bckpt(
    ckpt_id: u64,
    path: &Path,
    expected_sha: &[u8; 32],
) -> Result<Vec<u128>, String> {
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    let (manifest, _state) = decode_checkpoint_file(&bytes).map_err(|e| e.to_string())?;
    if manifest.ckpt_id.0 != ckpt_id {
        return Err(format!("ckpt id mismatch: {} != {ckpt_id}", manifest.ckpt_id.0));
    }
    if &bytes[92..124] != expected_sha {
        return Err("manifest_sha256 mismatch against pins.log".into());
    }
    Ok(manifest.page_refs.iter().map(|r| r.seg_uid.0).collect())
}

struct Fixture {
    seg_bytes: Vec<u8>,
    ckpt_bytes: Vec<u8>,
    sha: [u8; 32],
    page0: Vec<u8>,
    page1: Vec<u8>,
}

fn build_fixture_files(
    ckpt_id: u64,
    seg_uid: u128,
    compat: &BareCompatSpec,
) -> Fixture {
    let page0: Vec<u8> = (0..4096usize).map(|i| (i.wrapping_mul(17) ^ 0xA5) as u8).collect();
    let page1: Vec<u8> = (0..4096usize).map(|i| (i.wrapping_mul(31) ^ 0x5A) as u8).collect();
    let entry0 = SegmentPageEntry::new(CkptId(ckpt_id), 0, 64, 0, compat, &page0).unwrap();
    let entry1 = SegmentPageEntry::new(CkptId(ckpt_id), 1, 64, 1, compat, &page1).unwrap();
    let seg_header = SegmentHeader {
        seg_uid: SegUid(seg_uid),
        compat: compat.clone(),
        page_count: 2,
    };
    let mut seg_bytes = encode_segment_meta(&seg_header, &[entry0.clone(), entry1.clone()]).unwrap();
    seg_bytes.extend_from_slice(&page0);
    seg_bytes.extend_from_slice(&page1);

    let sampler = SamplerWire {
        rng_algo: RngAlgo::SplitMix64,
        rng_state: 0xDEAD_BEEF_CAFE_BABEu64,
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

    // Non-4KiB-multiple mutable state simulating DeltaNet SSM + conv + PLE + logits.
    let mutable_state: Vec<u8> = (0..5000usize).map(|i| (i.wrapping_mul(13) + 7) as u8).collect();
    let committed_tokens: Vec<u32> = (1..=133).collect();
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
        committed_tokens,
        sampler: Some(sampler),
    };
    let ckpt_bytes = encode_checkpoint_file(&manifest, &mutable_state).unwrap();
    let sha: [u8; 32] = ckpt_bytes[92..124].try_into().unwrap();
    Fixture {
        seg_bytes,
        ckpt_bytes,
        sha,
        page0,
        page1,
    }
}

#[test]
fn v2_foundation_end_to_end_lifecycle() {
    let temp = TempDir::new("lifecycle");
    let legacy_path = temp.0.join("legacy.bssd");
    fs::write(&legacy_path, b"BARESSD1-legacy-untouched").unwrap();

    let compat = sample_compat();
    let seg_uid = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210u128;

    let mut index = PinIndex::open_and_recover(&temp.0, validate_bckpt).unwrap();
    let ckpt_id = index.allocate_ckpt_id().unwrap();
    let Fixture {
        seg_bytes,
        ckpt_bytes,
        sha,
        page0,
        page1,
    } = build_fixture_files(ckpt_id, seg_uid, &compat);

    // Track full pages in PageMetaTable and confirm partial tail rejection.
    let mut table = PageMetaTable::new(4);
    let id0 = table.current_id(0).unwrap();
    let id1 = table.current_id(1).unwrap();
    let id_tail = table.current_id(2).unwrap();
    assert!(matches!(
        table.mark_backed(id_tail, 5, 64, seg_uid, 2, 0),
        Err(PageStateError::PartialPageCannotBeBacked {
            valid_tokens: 5,
            page_tokens: 64
        })
    ));
    let (seg_hdr, seg_entries) = decode_segment_meta(&seg_bytes[..SEG_PAYLOAD_OFFSET]).unwrap();
    assert_eq!(seg_hdr.seg_uid.0, seg_uid);
    table
        .mark_backed(id0, 64, 64, seg_uid, 0, seg_entries[0].page_crc32c)
        .unwrap();
    table
        .mark_backed(id1, 64, 64, seg_uid, 1, seg_entries[1].page_crc32c)
        .unwrap();

    index
        .publish_pinned_checkpoint(
            Checkpoint {
                ckpt_id,
                parent_ckpt_id: 0,
                manifest_sha256: sha,
                created_unix_ms: 1_798_000_000_000,
            },
            Some("auth-refactor"),
            &ckpt_bytes,
            &[seg_uid],
            &[(seg_uid, &seg_bytes)],
        )
        .unwrap();
    drop(index);

    // Cold reopen and verify everything through the real decoder validator.
    let mut reopened = PinIndex::open_and_recover(&temp.0, validate_bckpt).unwrap();
    assert_eq!(reopened.resolve_tag("auth-refactor"), Some(ckpt_id));
    assert!(reopened.is_protected_from_lru(seg_uid));

    let disk_ckpt = fs::read(temp.0.join("ckpt").join(ckpt_filename(ckpt_id))).unwrap();
    let (manifest, _state) = decode_checkpoint_file(&disk_ckpt).unwrap();
    let disk_seg = fs::read(temp.0.join("seg").join(seg_filename(seg_uid))).unwrap();
    let (_hdr, entries) = decode_segment_meta(&disk_seg[..SEG_PAYLOAD_OFFSET]).unwrap();
    entries[0].verify_page(&disk_seg[SEG_PAYLOAD_OFFSET..SEG_PAYLOAD_OFFSET + 4096], &compat).unwrap();
    entries[1]
        .verify_page(&disk_seg[SEG_PAYLOAD_OFFSET + 4096..SEG_PAYLOAD_OFFSET + 8192], &compat)
        .unwrap();
    assert_eq!(&disk_seg[SEG_PAYLOAD_OFFSET..SEG_PAYLOAD_OFFSET + 4096], page0.as_slice());
    assert_eq!(&disk_seg[SEG_PAYLOAD_OFFSET + 4096..SEG_PAYLOAD_OFFSET + 8192], page1.as_slice());

    // Verify decoded SamplerWire round-tripped intact.
    let sw = manifest.sampler.as_ref().unwrap();
    assert_eq!(sw.rng_algo, RngAlgo::SplitMix64);
    assert_eq!(sw.rng_state, 0xDEAD_BEEF_CAFE_BABEu64);
    assert_eq!(sw.initial_seed, Some(12345));
    assert!(sw.history_enabled);
    assert_eq!(sw.prompt_only_tokens, vec![10, 30]);
    assert_eq!(sw.generated_tokens, vec![20, 40]);

    // Tier compatibility checks.
    assert_eq!(
        evaluate_compatibility(&manifest.compat, manifest.recorded_tier, &compat, GuaranteeTier::BitwiseContinuation, true).unwrap(),
        GuaranteeTier::BitwiseContinuation
    );
    let mut fast_rt = compat.clone();
    fast_rt.exec_mode = ExecModeWire::Fast;
    assert!(matches!(
        evaluate_compatibility(&manifest.compat, manifest.recorded_tier, &fast_rt, GuaranteeTier::BitwiseContinuation, true),
        Err(FormatError::Incompatible { .. })
    ));
    let mut rebuilt_rt = compat.clone();
    rebuilt_rt.runtime_build_sha256 = [0x99; 32];
    assert_eq!(
        evaluate_compatibility(&manifest.compat, manifest.recorded_tier, &rebuilt_rt, GuaranteeTier::KvRestore, false).unwrap(),
        GuaranteeTier::KvRestore
    );
    let mut other_adapter = compat.clone();
    other_adapter.adapter_fp = [0xAA; 16];
    assert_eq!(
        evaluate_compatibility(&manifest.compat, manifest.recorded_tier, &other_adapter, GuaranteeTier::KvRestore, true).unwrap(),
        GuaranteeTier::ContextOnly
    );

    // ReadPinGuard protects segment across unpin until dropped.
    let guard = reopened.acquire_read_pin(seg_uid).unwrap();
    reopened.unpin_checkpoint(ckpt_id).unwrap();
    assert!(reopened.is_protected_from_lru(seg_uid));
    assert_eq!(reopened.gc_unreachable_segments().unwrap(), (0, 0));
    assert!(temp.0.join("seg").join(seg_filename(seg_uid)).exists());

    drop(guard);
    assert_eq!(table.invalidate_segment(seg_uid), 2);
    assert_eq!(table.backing(id0).unwrap(), PageBackingState::Unbacked);
    assert_eq!(table.backing(id1).unwrap(), PageBackingState::Unbacked);
    assert_eq!(
        reopened.gc_unreachable_segments().unwrap(),
        (1, seg_bytes.len() as u64)
    );
    assert!(!temp.0.join("seg").join(seg_filename(seg_uid)).exists());
    assert_eq!(fs::read(&legacy_path).unwrap(), b"BARESSD1-legacy-untouched");
}

#[test]
fn v2_corrupt_segment_page_or_index_fails_closed() {
    let temp = TempDir::new("corrupt");
    let compat = sample_compat();
    let seg_uid = 0xCAFE_BABEu128;

    let mut index = PinIndex::open_and_recover(&temp.0, validate_bckpt).unwrap();
    let ckpt_id = index.allocate_ckpt_id().unwrap();
    let Fixture {
        seg_bytes,
        ckpt_bytes,
        sha,
        ..
    } = build_fixture_files(ckpt_id, seg_uid, &compat);
    index
        .publish_pinned_checkpoint(
            Checkpoint {
                ckpt_id,
                parent_ckpt_id: 0,
                manifest_sha256: sha,
                created_unix_ms: 1_798_000_000_000,
            },
            None,
            &ckpt_bytes,
            &[seg_uid],
            &[(seg_uid, &seg_bytes)],
        )
        .unwrap();
    drop(index);

    // 1) Corrupt a payload byte: verify_page fails with CrcMismatch.
    let mut bad_payload = seg_bytes.clone();
    bad_payload[SEG_PAYLOAD_OFFSET + 10] ^= 0x01;
    let (_hdr, entries) = decode_segment_meta(&bad_payload[..SEG_PAYLOAD_OFFSET]).unwrap();
    assert!(matches!(
        entries[0].verify_page(&bad_payload[SEG_PAYLOAD_OFFSET..SEG_PAYLOAD_OFFSET + 4096], &compat),
        Err(FormatError::CrcMismatch)
    ));

    // 2) Corrupt origin_ckpt_id in page index: header CRC does not cover index,
    //    but SegmentPageEntry::verify_page still catches it.
    let mut bad_index = seg_bytes.clone();
    bad_index[4096] ^= 0x02;
    let (_hdr, entries) = decode_segment_meta(&bad_index[..SEG_PAYLOAD_OFFSET]).unwrap();
    assert!(matches!(
        entries[0].verify_page(&bad_index[SEG_PAYLOAD_OFFSET..SEG_PAYLOAD_OFFSET + 4096], &compat),
        Err(FormatError::CrcMismatch)
    ));

    // 3) Corrupt the .bckpt manifest on disk: reopen fails closed with DurableManifestInvalid.
    let ckpt_path = temp.0.join("ckpt").join(ckpt_filename(ckpt_id));
    let mut bad_ckpt = fs::read(&ckpt_path).unwrap();
    bad_ckpt[20] ^= 0x01;
    fs::write(&ckpt_path, &bad_ckpt).unwrap();
    assert!(matches!(
        PinIndex::open_and_recover(&temp.0, validate_bckpt),
        Err(IndexError::DurableManifestInvalid { ckpt_id: 1, .. })
    ));
}
