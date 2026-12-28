//! `.bssd` v2 on-disk formats: segments of KV pages and `.bckpt` checkpoint manifests.
//!
//! Pure byte codecs: no file I/O and no GPU state. Every field is explicit little endian.
//! Encoders validate what they write, so an encoded block always decodes again.
//!
//! Decoders check in this order:
//!
//! 1. Magic and version, which decide whether this layout applies at all (`BadMagic`,
//!    `UnsupportedVersion`).
//! 2. Reserved bytes at fixed offsets (`NonZeroReserved`).
//! 3. The CRC (`CrcMismatch`). Only then are counts and lengths trusted.
//! 4. Field ranges, reserved bytes whose position depends on a count, and SHA-256 digests.
//!
//! ```text
//! segment     [0, 4096)        SegmentHeader
//!             [4096, 36864)    1024 SegmentPageEntry slots; unused ones are all zero
//!             [36864, ..)      page_count payloads of compat.stored_page_bytes each
//!
//! checkpoint  [0, H)           fixed header, BareCompatSpec, page refs, tokens, optional
//!                              SamplerWire; zero padded to H (a multiple of 4096)
//!             [H, ..)          mutable state, zero padded to a multiple of 4096
//! ```

use std::fmt;

use sha2::{Digest, Sha256};

use super::crc::crc32c;
pub use super::page_state::ScopedPageId;

pub const PAGE_ALIGN: usize = 4096;
pub const MAX_SEG_PAGES: usize = 1024;
pub const SEG_HEADER_BYTES: usize = 4096;
pub const SEG_INDEX_ENTRY_BYTES: usize = 32;
pub const SEG_INDEX_BYTES: usize = MAX_SEG_PAGES * SEG_INDEX_ENTRY_BYTES;
pub const SEG_PAYLOAD_OFFSET: usize = SEG_HEADER_BYTES + SEG_INDEX_BYTES;
pub const MAX_STORED_PAGE_BYTES: u32 = 67_108_864;
pub const MAX_COMMITTED_TOKENS: u32 = 16_777_216;

pub const FORMAT_VERSION: u16 = 2;
pub const COMPAT_SPEC_BYTES: usize = 192;
pub const CKPT_FIXED_HEADER_BYTES: usize = 192;
pub const MANIFEST_PAGE_REF_BYTES: usize = 32;
/// Bytes of an encoded [`SamplerWire`] before its token lists.
pub const SAMPLER_FIXED_BYTES: usize = 64;

const COMPAT_MAGIC: &[u8; 4] = b"BCV2";
const SEG_MAGIC: &[u8; 4] = b"BSEG";
const CKPT_MAGIC: &[u8; 4] = b"BCKP";
const TOKEN_DOMAIN: &[u8] = b"BARE-BSSD-TOK-V2\0";
const MANIFEST_DOMAIN: &[u8] = b"BARE-BSSD-CKPT-V2\0";

/// Offset of the compat spec in a segment header.
const SEG_COMPAT_OFFSET: usize = 24;
const SEG_CRC_OFFSET: usize = 228;
const CKPT_MANIFEST_SHA_OFFSET: usize = 92;
const CKPT_CRC_OFFSET: usize = 124;
const CKPT_HAS_SAMPLER: u8 = 1;

/// [`BareCompatSpec::quant_flags`] bits.
pub mod quant_flags {
    pub const FP8_DENSE: u32 = 1 << 0;
    pub const NVFP4_KV: u32 = 1 << 1;
    pub const W4A4_EXPERTS: u32 = 1 << 2;
    pub const MMA_PREFILL: u32 = 1 << 3;
    pub const NATIVE_MOE: u32 = 1 << 4;
    pub const HAS_DRAFTER: u32 = 1 << 5;
    pub const KNOWN_MASK: u32 = 0x3F;
}

#[derive(Debug)]
pub enum FormatError {
    BadMagic,
    UnsupportedVersion,
    /// A reserved field, reserved flag bit or padding byte is not zero.
    NonZeroReserved,
    Truncated,
    TrailingBytes,
    InvalidField(&'static str),
    CrcMismatch,
    Sha256Mismatch,
    /// The data is intact but cannot be restored at the requested tier.
    Incompatible { reason: String },
    Io(std::io::Error),
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadMagic => f.write_str("bad magic"),
            Self::UnsupportedVersion => f.write_str("unsupported format version"),
            Self::NonZeroReserved => f.write_str("reserved bytes are not zero"),
            Self::Truncated => f.write_str("data is truncated"),
            Self::TrailingBytes => f.write_str("unexpected trailing bytes"),
            Self::InvalidField(name) => write!(f, "invalid field: {name}"),
            Self::CrcMismatch => f.write_str("CRC-32C mismatch"),
            Self::Sha256Mismatch => f.write_str("SHA-256 mismatch"),
            Self::Incompatible { reason } => write!(f, "incompatible checkpoint: {reason}"),
            Self::Io(e) => write!(f, "I/O error: {e}"),
        }
    }
}

impl std::error::Error for FormatError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for FormatError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

type Result<T> = std::result::Result<T, FormatError>;

fn ensure(ok: bool, field: &'static str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(FormatError::InvalidField(field))
    }
}

fn ensure_zero(bytes: &[u8]) -> Result<()> {
    if bytes.iter().all(|&b| b == 0) {
        Ok(())
    } else {
        Err(FormatError::NonZeroReserved)
    }
}

fn ensure_len(actual: usize, expected: usize) -> Result<()> {
    match actual.cmp(&expected) {
        std::cmp::Ordering::Less => Err(FormatError::Truncated),
        std::cmp::Ordering::Equal => Ok(()),
        std::cmp::Ordering::Greater => Err(FormatError::TrailingBytes),
    }
}

/// Appends little-endian fields to a byte buffer.
#[derive(Debug, Default)]
pub struct LeWriter {
    buf: Vec<u8>,
}

impl LeWriter {
    pub fn with_capacity(bytes: usize) -> Self {
        Self { buf: Vec::with_capacity(bytes) }
    }

    pub fn position(&self) -> usize {
        self.buf.len()
    }

    pub fn bytes(&mut self, v: &[u8]) {
        self.buf.extend_from_slice(v);
    }

    pub fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    pub fn u16(&mut self, v: u16) {
        self.bytes(&v.to_le_bytes());
    }

    pub fn u32(&mut self, v: u32) {
        self.bytes(&v.to_le_bytes());
    }

    pub fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }

    pub fn u128(&mut self, v: u128) {
        self.bytes(&v.to_le_bytes());
    }

    /// Writes zeros up to absolute offset `end`, which must not be behind the cursor.
    pub fn zero_to(&mut self, end: usize) {
        assert!(end >= self.buf.len(), "zero_to({end}) is behind offset {}", self.buf.len());
        self.buf.resize(end, 0);
    }

    pub fn into_vec(self) -> Vec<u8> {
        self.buf
    }

    fn into_array<const N: usize>(self) -> [u8; N] {
        self.buf.try_into().expect("encoded size matches its layout")
    }
}

/// Reads little-endian fields; running past the end is `Truncated`.
#[derive(Debug, Clone)]
pub struct LeReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> LeReader<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    pub fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.remaining() {
            return Err(FormatError::Truncated);
        }
        let out = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(out)
    }

    pub fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut out = [0; N];
        out.copy_from_slice(self.bytes(N)?);
        Ok(out)
    }

    pub fn u8(&mut self) -> Result<u8> {
        Ok(self.array::<1>()?[0])
    }

    pub fn u16(&mut self) -> Result<u16> {
        self.array().map(u16::from_le_bytes)
    }

    pub fn u32(&mut self) -> Result<u32> {
        self.array().map(u32::from_le_bytes)
    }

    pub fn u64(&mut self) -> Result<u64> {
        self.array().map(u64::from_le_bytes)
    }

    pub fn u128(&mut self) -> Result<u128> {
        self.array().map(u128::from_le_bytes)
    }

    /// Consumes `n` reserved bytes, all of which must be zero.
    pub fn zeros(&mut self, n: usize) -> Result<()> {
        ensure_zero(self.bytes(n)?)
    }

    /// Reads `n` tokens, checking the length before allocating.
    fn tokens(&mut self, n: usize) -> Result<Vec<u32>> {
        let bytes = self.bytes(n.checked_mul(4).ok_or(FormatError::Truncated)?)?;
        Ok(bytes.as_chunks().0.iter().map(|c| u32::from_le_bytes(*c)).collect())
    }
}

/// Checkpoint ID; valid IDs are at least 1 and `0` on disk means none.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CkptId(pub u64);

/// Segment UID; valid UIDs are not zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SegUid(pub u128);

macro_rules! wire_enum {
    ($(#[$doc:meta])* $name:ident: $int:ty, $field:literal { $($variant:ident = $value:literal),+ $(,)? }) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        #[repr($int)]
        pub enum $name {
            $($variant = $value),+
        }

        impl TryFrom<$int> for $name {
            type Error = FormatError;

            fn try_from(v: $int) -> Result<Self> {
                match v {
                    $($value => Ok(Self::$variant),)+
                    _ => Err(FormatError::InvalidField($field)),
                }
            }
        }
    };
}

wire_enum!(ArchKind: u16, "arch_kind" {
    Qwen4Moe = 1,
    Inkling2Loop = 2,
    MuseGlimmer = 3,
    Qwen3Moe = 4,
    Qwen35 = 5,
});

wire_enum!(KvFormat: u16, "kv_format" {
    Bf16 = 1,
    Fp16 = 2,
    Fp8E4m3 = 3,
    Nvfp4 = 4,
});

wire_enum!(ExecModeWire: u16, "exec_mode" {
    Exact = 1,
    Fast = 2,
});

wire_enum!(
    /// What a restore guarantees, weakest first.
    GuaranteeTier: u8, "recorded_tier" {
        ContextOnly = 1,
        KvRestore = 2,
        BitwiseContinuation = 3,
    }
);

/// Everything that decides whether saved state fits a runtime (192 bytes on disk).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BareCompatSpec {
    pub arch_kind: ArchKind,
    pub kv_format: KvFormat,
    pub exec_mode: ExecModeWire,
    /// [`quant_flags`] bits.
    pub quant_flags: u32,
    pub num_global_layers: u16,
    pub num_kv_heads: u16,
    pub head_dim_k: u16,
    pub head_dim_v: u16,
    pub page_tokens: u16,
    pub raw_page_bytes: u32,
    /// `raw_page_bytes` padded for O_DIRECT.
    pub stored_page_bytes: u32,
    /// For example `1210` for `sm_121a`; `0` in CPU tests.
    pub sm_arch_code: u32,
    pub model_fingerprint: [u8; 16],
    /// All zeros for the base model.
    pub adapter_fp: [u8; 16],
    /// All zeros without a drafter.
    pub drafter_fp: [u8; 16],
    pub layout_sha256: [u8; 32],
    pub runtime_build_sha256: [u8; 32],
}

impl BareCompatSpec {
    pub fn validate(&self) -> Result<()> {
        ensure(self.quant_flags & !quant_flags::KNOWN_MASK == 0, "quant_flags")?;
        ensure((1..=512).contains(&self.num_global_layers), "num_global_layers")?;
        ensure((1..=256).contains(&self.num_kv_heads), "num_kv_heads")?;
        ensure((1..=2048).contains(&self.head_dim_k), "head_dim_k")?;
        ensure((1..=2048).contains(&self.head_dim_v), "head_dim_v")?;
        ensure((1..=1024).contains(&self.page_tokens), "page_tokens")?;
        ensure(self.raw_page_bytes > 0, "raw_page_bytes")?;
        ensure(
            self.stored_page_bytes.is_multiple_of(PAGE_ALIGN as u32)
                && self.stored_page_bytes >= self.raw_page_bytes
                && self.stored_page_bytes <= MAX_STORED_PAGE_BYTES,
            "stored_page_bytes",
        )
    }

    pub fn encode(&self) -> Result<[u8; COMPAT_SPEC_BYTES]> {
        self.validate()?;
        let mut w = LeWriter::with_capacity(COMPAT_SPEC_BYTES);
        w.bytes(COMPAT_MAGIC);
        w.u16(FORMAT_VERSION);
        w.u16(self.arch_kind as u16);
        w.u16(self.kv_format as u16);
        w.u16(self.exec_mode as u16);
        w.u32(self.quant_flags);
        w.u16(self.num_global_layers);
        w.u16(self.num_kv_heads);
        w.u16(self.head_dim_k);
        w.u16(self.head_dim_v);
        w.u16(self.page_tokens);
        w.u16(0);
        w.u32(self.raw_page_bytes);
        w.u32(self.stored_page_bytes);
        w.u32(self.sm_arch_code);
        w.bytes(&self.model_fingerprint);
        w.bytes(&self.adapter_fp);
        w.bytes(&self.drafter_fp);
        w.bytes(&self.layout_sha256);
        w.bytes(&self.runtime_build_sha256);
        w.zero_to(COMPAT_SPEC_BYTES);
        Ok(w.into_array())
    }

    pub fn decode(buf: &[u8]) -> Result<Self> {
        ensure_len(buf.len(), COMPAT_SPEC_BYTES)?;
        let mut r = LeReader::new(buf);
        if r.bytes(4)? != COMPAT_MAGIC {
            return Err(FormatError::BadMagic);
        }
        if r.u16()? != FORMAT_VERSION {
            return Err(FormatError::UnsupportedVersion);
        }
        Self::check_reserved(buf)?;
        let arch_kind = r.u16()?.try_into()?;
        let kv_format = r.u16()?.try_into()?;
        let exec_mode = r.u16()?.try_into()?;
        let quant_flags = r.u32()?;
        let num_global_layers = r.u16()?;
        let num_kv_heads = r.u16()?;
        let head_dim_k = r.u16()?;
        let head_dim_v = r.u16()?;
        let page_tokens = r.u16()?;
        r.zeros(2)?;
        let spec = Self {
            arch_kind,
            kv_format,
            exec_mode,
            quant_flags,
            num_global_layers,
            num_kv_heads,
            head_dim_k,
            head_dim_v,
            page_tokens,
            raw_page_bytes: r.u32()?,
            stored_page_bytes: r.u32()?,
            sm_arch_code: r.u32()?,
            model_fingerprint: r.array()?,
            adapter_fp: r.array()?,
            drafter_fp: r.array()?,
            layout_sha256: r.array()?,
            runtime_build_sha256: r.array()?,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Checks the reserved bytes of an encoded spec without trusting anything else in it.
    fn check_reserved(buf: &[u8]) -> Result<()> {
        ensure_zero(&buf[26..28])?;
        ensure_zero(&buf[152..192])
    }

    /// Names of the fields that must match to reuse KV state but differ. Destructured so
    /// that a new field cannot be forgotten here.
    fn kv_mismatches(&self, other: &Self) -> Vec<&'static str> {
        let Self {
            arch_kind,
            kv_format,
            exec_mode,
            quant_flags,
            num_global_layers,
            num_kv_heads,
            head_dim_k,
            head_dim_v,
            page_tokens,
            raw_page_bytes,
            stored_page_bytes,
            sm_arch_code: _,
            model_fingerprint,
            adapter_fp,
            drafter_fp,
            layout_sha256,
            runtime_build_sha256: _,
        } = self;
        [
            ("model_fingerprint", *model_fingerprint == other.model_fingerprint),
            ("adapter_fp", *adapter_fp == other.adapter_fp),
            ("drafter_fp", *drafter_fp == other.drafter_fp),
            ("arch_kind", *arch_kind == other.arch_kind),
            ("kv_format", *kv_format == other.kv_format),
            ("exec_mode", *exec_mode == other.exec_mode),
            ("quant_flags", *quant_flags == other.quant_flags),
            ("num_global_layers", *num_global_layers == other.num_global_layers),
            ("num_kv_heads", *num_kv_heads == other.num_kv_heads),
            ("head_dim_k", *head_dim_k == other.head_dim_k),
            ("head_dim_v", *head_dim_v == other.head_dim_v),
            ("page_tokens", *page_tokens == other.page_tokens),
            ("raw_page_bytes", *raw_page_bytes == other.raw_page_bytes),
            ("stored_page_bytes", *stored_page_bytes == other.stored_page_bytes),
            ("layout_sha256", *layout_sha256 == other.layout_sha256),
        ]
        .into_iter()
        .filter_map(|(name, equal)| (!equal).then_some(name))
        .collect()
    }
}

/// First 4096 bytes of a segment file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentHeader {
    pub seg_uid: SegUid,
    pub compat: BareCompatSpec,
    pub page_count: u32,
}

impl SegmentHeader {
    /// Bytes of page payload after [`SEG_PAYLOAD_OFFSET`].
    pub fn payload_bytes(&self) -> u64 {
        self.page_count as u64 * self.compat.stored_page_bytes as u64
    }

    fn validate(&self) -> Result<()> {
        ensure(self.seg_uid.0 != 0, "seg_uid")?;
        ensure((1..=MAX_SEG_PAGES as u32).contains(&self.page_count), "page_count")
    }

    pub fn encode(&self) -> Result<[u8; SEG_HEADER_BYTES]> {
        self.validate()?;
        let mut w = LeWriter::with_capacity(SEG_HEADER_BYTES);
        w.bytes(SEG_MAGIC);
        w.u16(FORMAT_VERSION);
        w.u16(0);
        w.u128(self.seg_uid.0);
        w.bytes(&self.compat.encode()?);
        w.u32(self.page_count);
        w.u64(self.payload_bytes());
        let crc = crc32c(&w.buf);
        w.u32(crc);
        w.zero_to(SEG_HEADER_BYTES);
        Ok(w.into_array())
    }

    pub fn decode(buf: &[u8]) -> Result<Self> {
        ensure_len(buf.len(), SEG_HEADER_BYTES)?;
        let mut r = LeReader::new(buf);
        if r.bytes(4)? != SEG_MAGIC {
            return Err(FormatError::BadMagic);
        }
        if r.u16()? != FORMAT_VERSION {
            return Err(FormatError::UnsupportedVersion);
        }
        let compat_bytes = &buf[SEG_COMPAT_OFFSET..SEG_COMPAT_OFFSET + COMPAT_SPEC_BYTES];
        r.zeros(2)?;
        BareCompatSpec::check_reserved(compat_bytes)?;
        ensure_zero(&buf[SEG_CRC_OFFSET + 4..])?;
        if LeReader::new(&buf[SEG_CRC_OFFSET..]).u32()? != crc32c(&buf[..SEG_CRC_OFFSET]) {
            return Err(FormatError::CrcMismatch);
        }
        let seg_uid = SegUid(r.u128()?);
        let compat = BareCompatSpec::decode(r.bytes(COMPAT_SPEC_BYTES)?)?;
        let header = Self { seg_uid, compat, page_count: r.u32()? };
        header.validate()?;
        ensure(r.u64()? == header.payload_bytes(), "payload_bytes")?;
        Ok(header)
    }
}

/// One slot of a segment's page index (32 bytes on disk).
///
/// The header CRC does not cover the index, so `page_crc32c` protects the entry as well as
/// its page: see [`SegmentPageEntry::expected_crc32c`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentPageEntry {
    pub origin_ckpt_id: CkptId,
    pub logical_page_idx: u32,
    pub valid_tokens: u16,
    /// Offset from [`SEG_PAYLOAD_OFFSET`]; always slot index times `stored_page_bytes`.
    pub rel_offset: u64,
    pub page_crc32c: u32,
}

impl SegmentPageEntry {
    /// Builds the entry for `slot_idx`, sealing the CRC of its stored page.
    pub fn new(
        origin_ckpt_id: CkptId,
        logical_page_idx: u32,
        valid_tokens: u16,
        slot_idx: u32,
        compat: &BareCompatSpec,
        stored_page: &[u8],
    ) -> Result<Self> {
        ensure_len(stored_page.len(), compat.stored_page_bytes as usize)?;
        let mut entry = Self {
            origin_ckpt_id,
            logical_page_idx,
            valid_tokens,
            rel_offset: slot_idx as u64 * compat.stored_page_bytes as u64,
            page_crc32c: 0,
        };
        entry.page_crc32c = entry.expected_crc32c(crc32c(stored_page));
        entry.validate(slot_idx as usize, compat)?;
        Ok(entry)
    }

    /// `crc32c(entry[0..16] || LE32(crc32c(stored_page)))`, where `entry[0..16]` is
    /// `origin_ckpt_id`, `logical_page_idx`, `valid_tokens` and `entry_flags`.
    ///
    /// Covering the identity fields catches a damaged index entry whose fields are still in
    /// range. `rel_offset` is left out because its only legal value follows from the slot, so
    /// decoding already checks it, and a page keeps its CRC when copied to another slot.
    pub fn expected_crc32c(&self, stored_page_crc32c: u32) -> u32 {
        let mut w = LeWriter::with_capacity(20);
        w.u64(self.origin_ckpt_id.0);
        w.u32(self.logical_page_idx);
        w.u16(self.valid_tokens);
        w.u16(0);
        w.u32(stored_page_crc32c);
        crc32c(&w.buf)
    }

    /// Checks this entry and its whole stored page, padding included.
    pub fn verify_page(&self, stored_page: &[u8], compat: &BareCompatSpec) -> Result<()> {
        ensure_len(stored_page.len(), compat.stored_page_bytes as usize)?;
        if self.expected_crc32c(crc32c(stored_page)) == self.page_crc32c {
            Ok(())
        } else {
            Err(FormatError::CrcMismatch)
        }
    }

    fn validate(&self, slot_idx: usize, compat: &BareCompatSpec) -> Result<()> {
        ensure(slot_idx < MAX_SEG_PAGES, "slot_idx")?;
        ensure(self.origin_ckpt_id.0 >= 1, "origin_ckpt_id")?;
        ensure((1..=compat.page_tokens).contains(&self.valid_tokens), "valid_tokens")?;
        ensure(self.rel_offset == slot_idx as u64 * compat.stored_page_bytes as u64, "rel_offset")
    }

    pub fn encode(&self, slot_idx: usize, compat: &BareCompatSpec) -> Result<[u8; SEG_INDEX_ENTRY_BYTES]> {
        self.validate(slot_idx, compat)?;
        let mut w = LeWriter::with_capacity(SEG_INDEX_ENTRY_BYTES);
        w.u64(self.origin_ckpt_id.0);
        w.u32(self.logical_page_idx);
        w.u16(self.valid_tokens);
        w.u16(0);
        w.u64(self.rel_offset);
        w.u32(self.page_crc32c);
        w.u32(0);
        Ok(w.into_array())
    }

    /// Checks the fields' ranges; [`Self::verify_page`] checks the CRC.
    pub fn decode(buf: &[u8], slot_idx: usize, compat: &BareCompatSpec) -> Result<Self> {
        ensure_len(buf.len(), SEG_INDEX_ENTRY_BYTES)?;
        let mut r = LeReader::new(buf);
        let origin_ckpt_id = CkptId(r.u64()?);
        let logical_page_idx = r.u32()?;
        let valid_tokens = r.u16()?;
        r.zeros(2)?;
        let entry = Self {
            origin_ckpt_id,
            logical_page_idx,
            valid_tokens,
            rel_offset: r.u64()?,
            page_crc32c: r.u32()?,
        };
        r.zeros(4)?;
        entry.validate(slot_idx, compat)?;
        Ok(entry)
    }
}

/// Encodes the [`SEG_PAYLOAD_OFFSET`] bytes before a segment's payloads.
pub fn encode_segment_meta(header: &SegmentHeader, entries: &[SegmentPageEntry]) -> Result<Vec<u8>> {
    ensure(entries.len() == header.page_count as usize, "page_count")?;
    let mut w = LeWriter::with_capacity(SEG_PAYLOAD_OFFSET);
    w.bytes(&header.encode()?);
    for (slot, entry) in entries.iter().enumerate() {
        w.bytes(&entry.encode(slot, &header.compat)?);
    }
    w.zero_to(SEG_PAYLOAD_OFFSET);
    Ok(w.into_vec())
}

/// Decodes a segment's header and index. Page CRCs still need
/// [`SegmentPageEntry::verify_page`].
pub fn decode_segment_meta(buf: &[u8]) -> Result<(SegmentHeader, Vec<SegmentPageEntry>)> {
    ensure_len(buf.len(), SEG_PAYLOAD_OFFSET)?;
    let (header, index) = buf.split_at(SEG_HEADER_BYTES);
    let header = SegmentHeader::decode(header)?;
    let (used, unused) = index.split_at(header.page_count as usize * SEG_INDEX_ENTRY_BYTES);
    ensure_zero(unused)?;
    let entries = used
        .as_chunks::<SEG_INDEX_ENTRY_BYTES>()
        .0
        .iter()
        .enumerate()
        .map(|(slot, bytes)| SegmentPageEntry::decode(bytes, slot, &header.compat))
        .collect::<Result<_>>()?;
    Ok((header, entries))
}

wire_enum!(
    /// `GreedyNone` draws no random numbers; `SplitMix64` is [`crate::sampling::Rng`].
    RngAlgo: u8, "rng_algo" {
        GreedyNone = 0,
        SplitMix64 = 1,
    }
);

/// Sampler state needed to continue generation, matching [`crate::sampling`].
///
/// ```text
/// 0   u32  total encoded bytes        28  u32  top_p bits
/// 4   u8   rng_algo                   32  u32  top_k (0 = off)
/// 5   u8   seed_present               36  u32  presence_penalty bits
/// 6   u8   history_enabled            40  u32  repetition_penalty bits
/// 7   u8   reserved                   44  u32  prompt_len
/// 8   u64  rng_state                  48  u32  prompt_only count
/// 16  u64  initial_seed               52  u32  generated count
/// 24  u32  temperature bits           56  [u8; 8] reserved
/// 64  prompt_only tokens (u32 each), then generated tokens (u32 each)
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SamplerWire {
    pub rng_algo: RngAlgo,
    pub rng_state: u64,
    /// The request's seed; `None` when it was drawn from the clock.
    pub initial_seed: Option<u64>,
    pub temperature_bits: u32,
    pub top_p_bits: u32,
    pub top_k: u32,
    pub presence_penalty_bits: u32,
    pub repetition_penalty_bits: u32,
    pub prompt_len: u32,
    /// Whether the penalty history is tracked; both token lists are empty otherwise.
    pub history_enabled: bool,
    /// Tokens seen only in the prompt (`TokenHistory::state` 1), strictly ascending.
    pub prompt_only_tokens: Vec<u32>,
    /// Tokens seen in the output (`TokenHistory::state` 2), strictly ascending.
    pub generated_tokens: Vec<u32>,
}

impl SamplerWire {
    fn validate(&self) -> Result<()> {
        for (bits, name) in [
            (self.temperature_bits, "temperature"),
            (self.top_p_bits, "top_p"),
            (self.presence_penalty_bits, "presence_penalty"),
            (self.repetition_penalty_bits, "repetition_penalty"),
        ] {
            ensure(f32::from_bits(bits).is_finite(), name)?;
        }
        let (prompt, generated) = (&self.prompt_only_tokens, &self.generated_tokens);
        ensure(self.history_enabled || (prompt.is_empty() && generated.is_empty()), "history_enabled")?;
        ensure(prompt.is_sorted_by(|a, b| a < b), "prompt_only_tokens")?;
        ensure(generated.is_sorted_by(|a, b| a < b), "generated_tokens")?;
        ensure(prompt.iter().all(|t| generated.binary_search(t).is_err()), "token history overlap")
    }
}

pub fn encode_sampler_wire(s: &SamplerWire) -> Result<Vec<u8>> {
    s.validate()?;
    let bytes = SAMPLER_FIXED_BYTES + 4 * (s.prompt_only_tokens.len() + s.generated_tokens.len());
    let mut w = LeWriter::with_capacity(bytes);
    w.u32(bytes.try_into().map_err(|_| FormatError::InvalidField("sampler length"))?);
    w.u8(s.rng_algo as u8);
    w.u8(s.initial_seed.is_some() as u8);
    w.u8(s.history_enabled as u8);
    w.u8(0);
    w.u64(s.rng_state);
    w.u64(s.initial_seed.unwrap_or(0));
    w.u32(s.temperature_bits);
    w.u32(s.top_p_bits);
    w.u32(s.top_k);
    w.u32(s.presence_penalty_bits);
    w.u32(s.repetition_penalty_bits);
    w.u32(s.prompt_len);
    // Both counts fit: they are smaller than the total checked above.
    w.u32(s.prompt_only_tokens.len() as u32);
    w.u32(s.generated_tokens.len() as u32);
    w.zero_to(SAMPLER_FIXED_BYTES);
    for t in s.prompt_only_tokens.iter().chain(&s.generated_tokens) {
        w.u32(*t);
    }
    Ok(w.into_vec())
}

/// Decodes exactly one encoded [`SamplerWire`]. It has no checksum of its own; inside a
/// checkpoint the manifest digests cover it.
pub fn decode_sampler_wire(buf: &[u8]) -> Result<SamplerWire> {
    let flag = |v: u8, name| {
        ensure(v <= 1, name)?;
        Ok::<_, FormatError>(v == 1)
    };
    let mut r = LeReader::new(buf);
    ensure_len(buf.len(), r.u32()? as usize)?;
    let rng_algo = r.u8()?.try_into()?;
    let seed_present = flag(r.u8()?, "seed_present")?;
    let history_enabled = flag(r.u8()?, "history_enabled")?;
    r.zeros(1)?;
    let rng_state = r.u64()?;
    let seed = r.u64()?;
    ensure(seed_present || seed == 0, "initial_seed")?;
    let temperature_bits = r.u32()?;
    let top_p_bits = r.u32()?;
    let top_k = r.u32()?;
    let presence_penalty_bits = r.u32()?;
    let repetition_penalty_bits = r.u32()?;
    let prompt_len = r.u32()?;
    let prompt_only = r.u32()? as usize;
    let generated = r.u32()? as usize;
    r.zeros(8)?;
    let sampler = SamplerWire {
        rng_algo,
        rng_state,
        initial_seed: seed_present.then_some(seed),
        temperature_bits,
        top_p_bits,
        top_k,
        presence_penalty_bits,
        repetition_penalty_bits,
        prompt_len,
        history_enabled,
        prompt_only_tokens: r.tokens(prompt_only)?,
        generated_tokens: r.tokens(generated)?,
    };
    ensure_len(r.remaining(), 0)?;
    sampler.validate()?;
    Ok(sampler)
}

/// Where a checkpoint finds one global KV page (32 bytes on disk).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestPageRef {
    pub seg_uid: SegUid,
    pub slot_idx: u32,
    pub valid_tokens: u16,
    /// Must equal the referenced [`SegmentPageEntry::page_crc32c`].
    pub expected_page_crc32c: u32,
}

impl ManifestPageRef {
    fn validate(&self, compat: &BareCompatSpec) -> Result<()> {
        ensure(self.seg_uid.0 != 0, "seg_uid")?;
        ensure((self.slot_idx as usize) < MAX_SEG_PAGES, "slot_idx")?;
        ensure((1..=compat.page_tokens).contains(&self.valid_tokens), "valid_tokens")
    }

    pub fn encode(&self, compat: &BareCompatSpec) -> Result<[u8; MANIFEST_PAGE_REF_BYTES]> {
        self.validate(compat)?;
        let mut w = LeWriter::with_capacity(MANIFEST_PAGE_REF_BYTES);
        w.u128(self.seg_uid.0);
        w.u32(self.slot_idx);
        w.u16(self.valid_tokens);
        w.u16(0);
        w.u32(self.expected_page_crc32c);
        w.u32(0);
        Ok(w.into_array())
    }

    pub fn decode(buf: &[u8], compat: &BareCompatSpec) -> Result<Self> {
        ensure_len(buf.len(), MANIFEST_PAGE_REF_BYTES)?;
        let mut r = LeReader::new(buf);
        let seg_uid = SegUid(r.u128()?);
        let slot_idx = r.u32()?;
        let valid_tokens = r.u16()?;
        r.zeros(2)?;
        let page_ref = Self { seg_uid, slot_idx, valid_tokens, expected_page_crc32c: r.u32()? };
        r.zeros(4)?;
        page_ref.validate(compat)?;
        Ok(page_ref)
    }
}

/// Contents of a `.bckpt` header block. Counts, sizes and digests that follow from these
/// fields are computed by the encoder and checked by the decoder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointManifest {
    pub recorded_tier: GuaranteeTier,
    pub ckpt_id: CkptId,
    /// Older than `ckpt_id`; `None` for a root checkpoint.
    pub parent_ckpt_id: Option<CkptId>,
    pub created_unix_ms: u64,
    pub tail_kv_tokens: u16,
    /// Mutable state size before zero padding.
    pub mutable_state_bytes: u64,
    /// CRC-32C of the unpadded mutable state.
    pub mutable_state_crc32c: u32,
    pub compat: BareCompatSpec,
    pub page_refs: Vec<ManifestPageRef>,
    pub committed_tokens: Vec<u32>,
    pub sampler: Option<SamplerWire>,
}

impl CheckpointManifest {
    fn validate(&self) -> Result<()> {
        ensure(self.ckpt_id.0 >= 1, "ckpt_id")?;
        ensure(self.parent_ckpt_id.is_none_or(|p| (1..self.ckpt_id.0).contains(&p.0)), "parent_ckpt_id")?;
        ensure((1..=MAX_COMMITTED_TOKENS as usize).contains(&self.committed_tokens.len()), "committed_tokens")
    }
}

/// SHA-256 of `"BARE-BSSD-TOK-V2\0" || LE64(tokens.len()) || tokens as LE32`.
pub fn token_stream_sha256(tokens: &[u32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(TOKEN_DOMAIN);
    h.update((tokens.len() as u64).to_le_bytes());
    for t in tokens {
        h.update(t.to_le_bytes());
    }
    h.finalize().into()
}

/// SHA-256 of the domain and the unpadded header block with both manifest digests zeroed.
fn manifest_sha256(zeroed_logical: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(MANIFEST_DOMAIN);
    h.update(zeroed_logical);
    h.finalize().into()
}

/// Encodes the zero-padded `[0, header_block_bytes)` block of a `.bckpt` file.
///
/// `manifest_crc32c` is the CRC-32C of this whole block, padding and `manifest_sha256`
/// included, with the CRC field itself (`[124, 128)`) set to zero.
pub fn encode_checkpoint_header_block(m: &CheckpointManifest) -> Result<Vec<u8>> {
    m.validate()?;
    let sampler = m.sampler.as_ref().map(encode_sampler_wire).transpose()?;
    let logical = CKPT_FIXED_HEADER_BYTES
        + COMPAT_SPEC_BYTES
        + MANIFEST_PAGE_REF_BYTES * m.page_refs.len()
        + 4 * m.committed_tokens.len()
        + sampler.as_ref().map_or(0, Vec::len);
    let block_bytes = logical.next_multiple_of(PAGE_ALIGN);
    let mut w = LeWriter::with_capacity(block_bytes);
    w.bytes(CKPT_MAGIC);
    w.u16(FORMAT_VERSION);
    w.u8(m.recorded_tier as u8);
    w.u8(if sampler.is_some() { CKPT_HAS_SAMPLER } else { 0 });
    w.u64(m.ckpt_id.0);
    w.u64(m.parent_ckpt_id.map_or(0, |p| p.0));
    w.u64(m.created_unix_ms);
    w.u32(m.committed_tokens.len() as u32);
    w.u32(m.page_refs.len().try_into().map_err(|_| FormatError::InvalidField("global_page_count"))?);
    w.u16(m.tail_kv_tokens);
    w.u16(0);
    w.u64(m.mutable_state_bytes);
    w.u32(m.mutable_state_crc32c);
    w.u32(block_bytes.try_into().map_err(|_| FormatError::InvalidField("header_block_bytes"))?);
    w.bytes(&token_stream_sha256(&m.committed_tokens));
    // Both manifest digests stay zero until the rest is written.
    w.zero_to(CKPT_FIXED_HEADER_BYTES);
    w.bytes(&m.compat.encode()?);
    for page_ref in &m.page_refs {
        w.bytes(&page_ref.encode(&m.compat)?);
    }
    for t in &m.committed_tokens {
        w.u32(*t);
    }
    w.bytes(sampler.as_deref().unwrap_or_default());
    debug_assert_eq!(w.position(), logical);
    let sha = manifest_sha256(&w.buf);
    w.zero_to(block_bytes);
    let mut block = w.into_vec();
    block[CKPT_MANIFEST_SHA_OFFSET..CKPT_CRC_OFFSET].copy_from_slice(&sha);
    let crc = crc32c(&block);
    block[CKPT_CRC_OFFSET..CKPT_CRC_OFFSET + 4].copy_from_slice(&crc.to_le_bytes());
    Ok(block)
}

/// Reads `header_block_bytes` from the start of a `.bckpt` file so that a reader knows how
/// much to pass to [`decode_checkpoint_header_block`]. The value is not authenticated yet:
/// compare it with the file length before allocating.
pub fn peek_header_block_bytes(prefix: &[u8]) -> Result<usize> {
    let mut r = LeReader::new(prefix);
    if r.bytes(4)? != CKPT_MAGIC {
        return Err(FormatError::BadMagic);
    }
    if r.u16()? != FORMAT_VERSION {
        return Err(FormatError::UnsupportedVersion);
    }
    r.bytes(50)?;
    let bytes = r.u32()? as usize;
    ensure(bytes > 0 && bytes.is_multiple_of(PAGE_ALIGN), "header_block_bytes")?;
    Ok(bytes)
}

/// Decodes and fully verifies a header block. `block` must be exactly the
/// `[0, header_block_bytes)` range of the file.
pub fn decode_checkpoint_header_block(block: &[u8]) -> Result<CheckpointManifest> {
    if block.len() < PAGE_ALIGN {
        return Err(FormatError::Truncated);
    }
    let mut r = LeReader::new(block);
    if r.bytes(4)? != CKPT_MAGIC {
        return Err(FormatError::BadMagic);
    }
    if r.u16()? != FORMAT_VERSION {
        return Err(FormatError::UnsupportedVersion);
    }
    let compat_bytes = &block[CKPT_FIXED_HEADER_BYTES..CKPT_FIXED_HEADER_BYTES + COMPAT_SPEC_BYTES];
    ensure_zero(&[block[7] & !CKPT_HAS_SAMPLER])?;
    ensure_zero(&block[42..44])?;
    ensure_zero(&block[CKPT_CRC_OFFSET + 4..CKPT_FIXED_HEADER_BYTES])?;
    BareCompatSpec::check_reserved(compat_bytes)?;

    let mut zeroed = block.to_vec();
    zeroed[CKPT_CRC_OFFSET..CKPT_CRC_OFFSET + 4].fill(0);
    if LeReader::new(&block[CKPT_CRC_OFFSET..]).u32()? != crc32c(&zeroed) {
        return Err(FormatError::CrcMismatch);
    }
    zeroed[CKPT_MANIFEST_SHA_OFFSET..CKPT_CRC_OFFSET].fill(0);

    let recorded_tier = r.u8()?.try_into()?;
    let has_sampler = r.u8()? & CKPT_HAS_SAMPLER != 0;
    let ckpt_id = CkptId(r.u64()?);
    let parent = r.u64()?;
    let created_unix_ms = r.u64()?;
    let token_count = r.u32()?;
    ensure((1..=MAX_COMMITTED_TOKENS).contains(&token_count), "committed_tokens")?;
    let page_count = r.u32()? as usize;
    let tail_kv_tokens = r.u16()?;
    r.zeros(2)?;
    let mutable_state_bytes = r.u64()?;
    let mutable_state_crc32c = r.u32()?;
    let header_block_bytes = r.u32()? as usize;
    ensure(header_block_bytes.is_multiple_of(PAGE_ALIGN), "header_block_bytes")?;
    ensure_len(block.len(), header_block_bytes)?;
    let token_sha: [u8; 32] = r.array()?;
    let manifest_sha: [u8; 32] = r.array()?;
    r.bytes(CKPT_FIXED_HEADER_BYTES - CKPT_CRC_OFFSET)?;

    let compat = BareCompatSpec::decode(r.bytes(COMPAT_SPEC_BYTES)?)?;
    let ref_bytes = page_count.checked_mul(MANIFEST_PAGE_REF_BYTES).ok_or(FormatError::Truncated)?;
    let page_refs = r
        .bytes(ref_bytes)?
        .as_chunks::<MANIFEST_PAGE_REF_BYTES>()
        .0
        .iter()
        .map(|bytes| ManifestPageRef::decode(bytes, &compat))
        .collect::<Result<_>>()?;
    let committed_tokens = r.tokens(token_count as usize)?;
    let sampler = if has_sampler {
        let bytes = r.clone().u32()? as usize;
        Some(decode_sampler_wire(r.bytes(bytes)?)?)
    } else {
        None
    };
    let logical = r.position();
    ensure_zero(&block[logical..])?;
    ensure(header_block_bytes == logical.next_multiple_of(PAGE_ALIGN), "header_block_bytes")?;
    if manifest_sha256(&zeroed[..logical]) != manifest_sha || token_stream_sha256(&committed_tokens) != token_sha {
        return Err(FormatError::Sha256Mismatch);
    }
    let manifest = CheckpointManifest {
        recorded_tier,
        ckpt_id,
        parent_ckpt_id: (parent != 0).then_some(CkptId(parent)),
        created_unix_ms,
        tail_kv_tokens,
        mutable_state_bytes,
        mutable_state_crc32c,
        compat,
        page_refs,
        committed_tokens,
        sampler,
    };
    manifest.validate()?;
    Ok(manifest)
}

/// Checks the padded mutable state that follows the header block and returns it unpadded.
pub fn verify_mutable_state_payload<'a>(m: &CheckpointManifest, padded: &'a [u8]) -> Result<&'a [u8]> {
    let bytes = usize::try_from(m.mutable_state_bytes).map_err(|_| FormatError::Truncated)?;
    ensure_len(padded.len(), bytes.checked_next_multiple_of(PAGE_ALIGN).ok_or(FormatError::Truncated)?)?;
    let (state, padding) = padded.split_at(bytes);
    ensure_zero(padding)?;
    if crc32c(state) != m.mutable_state_crc32c {
        return Err(FormatError::CrcMismatch);
    }
    Ok(state)
}

/// Encodes a whole `.bckpt` file in memory. `state` must match the size and CRC in `m`.
pub fn encode_checkpoint_file(m: &CheckpointManifest, state: &[u8]) -> Result<Vec<u8>> {
    let mut file = encode_checkpoint_header_block(m)?;
    let header_bytes = file.len();
    file.extend_from_slice(state);
    file.resize(file.len().next_multiple_of(PAGE_ALIGN), 0);
    verify_mutable_state_payload(m, &file[header_bytes..])?;
    Ok(file)
}

/// Decodes and verifies a whole `.bckpt` file, returning the unpadded mutable state.
pub fn decode_checkpoint_file(file: &[u8]) -> Result<(CheckpointManifest, &[u8])> {
    let (block, padded) = file.split_at_checked(peek_header_block_bytes(file)?).ok_or(FormatError::Truncated)?;
    let manifest = decode_checkpoint_header_block(block)?;
    let state = verify_mutable_state_payload(&manifest, padded)?;
    Ok((manifest, state))
}

/// Decides at which tier a checkpoint can be restored on `runtime`, returning the tier the
/// caller must then deliver. Integrity checks must already have passed.
///
/// `allow_context_fallback` turns a failed `KvRestore` into `ContextOnly`. It never applies
/// to `BitwiseContinuation`, which is either honoured or refused.
pub fn evaluate_compatibility(
    saved: &BareCompatSpec,
    recorded_tier: GuaranteeTier,
    runtime: &BareCompatSpec,
    min_tier: GuaranteeTier,
    allow_context_fallback: bool,
) -> Result<GuaranteeTier> {
    let incompatible = |reason: String| Err(FormatError::Incompatible { reason });
    let mut mismatches = saved.kv_mismatches(runtime);
    match min_tier {
        GuaranteeTier::ContextOnly => Ok(GuaranteeTier::ContextOnly),
        GuaranteeTier::KvRestore => {
            if recorded_tier >= GuaranteeTier::KvRestore && mismatches.is_empty() {
                Ok(GuaranteeTier::KvRestore)
            } else if allow_context_fallback {
                Ok(GuaranteeTier::ContextOnly)
            } else if mismatches.is_empty() {
                incompatible("checkpoint was recorded as context only".into())
            } else {
                incompatible(format!("KV restore needs matching {}", mismatches.join(", ")))
            }
        }
        GuaranteeTier::BitwiseContinuation => {
            if recorded_tier != GuaranteeTier::BitwiseContinuation {
                return incompatible(format!("checkpoint was recorded as {recorded_tier:?}, not BitwiseContinuation"));
            }
            if runtime.exec_mode != ExecModeWire::Exact {
                return incompatible("bitwise continuation needs the exact execution mode".into());
            }
            if saved.sm_arch_code != runtime.sm_arch_code {
                mismatches.push("sm_arch_code");
            }
            if saved.runtime_build_sha256 != runtime.runtime_build_sha256 {
                mismatches.push("runtime_build_sha256");
            }
            if saved != runtime {
                return incompatible(format!("bitwise continuation needs matching {}", mismatches.join(", ")));
            }
            Ok(GuaranteeTier::BitwiseContinuation)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use GuaranteeTier::{BitwiseContinuation, ContextOnly, KvRestore};

    macro_rules! assert_err {
        ($result:expr, $pattern:pat) => {
            assert_err!($result, $pattern, "")
        };
        ($result:expr, $pattern:pat, $($context:tt)+) => {{
            let result = $result;
            assert!(matches!(result, Err($pattern)), "got {result:?} {}", format!($($context)+));
        }};
    }

    fn compat() -> BareCompatSpec {
        BareCompatSpec {
            arch_kind: ArchKind::Qwen4Moe,
            kv_format: KvFormat::Bf16,
            exec_mode: ExecModeWire::Exact,
            quant_flags: quant_flags::W4A4_EXPERTS | quant_flags::HAS_DRAFTER,
            num_global_layers: 48,
            num_kv_heads: 8,
            head_dim_k: 128,
            head_dim_v: 130,
            page_tokens: 64,
            raw_page_bytes: 5000,
            stored_page_bytes: 8192,
            sm_arch_code: 1210,
            model_fingerprint: [0x11; 16],
            adapter_fp: [0x22; 16],
            drafter_fp: [0x33; 16],
            layout_sha256: [0x44; 32],
            runtime_build_sha256: [0x55; 32],
        }
    }

    fn page(slot: u32) -> Vec<u8> {
        (0..8192u32).map(|i| (i.wrapping_mul(31) >> 3) as u8 ^ slot as u8).collect()
    }

    fn segment() -> (SegmentHeader, Vec<SegmentPageEntry>) {
        let header = SegmentHeader { seg_uid: SegUid(0xABCD << 100 | 7), compat: compat(), page_count: 3 };
        let entries = (0..3)
            .map(|s| SegmentPageEntry::new(CkptId(9), 40 + s, 64 - s as u16, s, &header.compat, &page(s)).unwrap())
            .collect();
        (header, entries)
    }

    fn sampler() -> SamplerWire {
        SamplerWire {
            rng_algo: RngAlgo::SplitMix64,
            rng_state: 0x0123_4567_89AB_CDEF,
            initial_seed: Some(42),
            temperature_bits: 0.7f32.to_bits(),
            top_p_bits: 0.95f32.to_bits(),
            top_k: 40,
            presence_penalty_bits: 0.5f32.to_bits(),
            repetition_penalty_bits: 1.1f32.to_bits(),
            prompt_len: 100,
            history_enabled: true,
            prompt_only_tokens: vec![1, 5, 900],
            generated_tokens: vec![0, 6, 901, u32::MAX],
        }
    }

    fn state() -> Vec<u8> {
        (0..5000u32).map(|i| (i % 251) as u8).collect()
    }

    fn manifest() -> CheckpointManifest {
        CheckpointManifest {
            recorded_tier: BitwiseContinuation,
            ckpt_id: CkptId(12),
            parent_ckpt_id: Some(CkptId(11)),
            created_unix_ms: 1_700_000_000_123,
            tail_kv_tokens: 22,
            mutable_state_bytes: state().len() as u64,
            mutable_state_crc32c: crc32c(&state()),
            compat: compat(),
            page_refs: segment()
                .1
                .iter()
                .zip(0..)
                .map(|(e, slot_idx)| ManifestPageRef {
                    seg_uid: SegUid(77),
                    slot_idx,
                    valid_tokens: e.valid_tokens,
                    expected_page_crc32c: e.page_crc32c,
                })
                .collect(),
            committed_tokens: (0..150).map(|i| i * 7).collect(),
            sampler: Some(sampler()),
        }
    }

    const REFS: usize = CKPT_FIXED_HEADER_BYTES + COMPAT_SPEC_BYTES;
    const TOKENS: usize = REFS + 3 * MANIFEST_PAGE_REF_BYTES;
    const SAMPLER: usize = TOKENS + 4 * 150;
    const LOGICAL: usize = SAMPLER + SAMPLER_FIXED_BYTES + 4 * 7;

    fn reseal_crc(block: &mut [u8]) {
        block[124..128].fill(0);
        let crc = crc32c(block);
        block[124..128].copy_from_slice(&crc.to_le_bytes());
    }

    /// Recomputes both manifest digests, as a buggy or hostile writer could.
    fn reseal(block: &mut [u8]) {
        block[92..128].fill(0);
        let sha = manifest_sha256(&block[..LOGICAL]);
        block[92..124].copy_from_slice(&sha);
        reseal_crc(block);
    }

    fn reseal_segment(buf: &mut [u8]) {
        let crc = crc32c(&buf[..228]);
        buf[228..232].copy_from_slice(&crc.to_le_bytes());
    }

    #[test]
    fn crc32c_known_answers() {
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        assert_eq!(crc32c(b""), 0);
        assert_eq!(crc32c(&[0; 32]), 0x8A91_36AA);
    }

    #[test]
    fn golden_sizes() {
        assert_eq!(SEG_INDEX_BYTES, 32_768);
        assert_eq!(SEG_PAYLOAD_OFFSET, 36_864);
        assert_eq!(quant_flags::KNOWN_MASK, (1 << 6) - 1);
        assert_eq!(compat().encode().unwrap().len(), 192);
        let (header, entries) = segment();
        assert_eq!(header.encode().unwrap().len(), 4096);
        assert_eq!(entries[0].encode(0, &header.compat).unwrap().len(), 32);
        assert_eq!(encode_segment_meta(&header, &entries).unwrap().len(), 36_864);
        assert_eq!(CKPT_FIXED_HEADER_BYTES, 192);
        assert_eq!(manifest().page_refs[0].encode(&compat()).unwrap().len(), 32);
        assert_eq!(encode_checkpoint_header_block(&manifest()).unwrap().len(), 4096);
    }

    #[test]
    fn golden_offsets() {
        let c = compat().encode().unwrap();
        assert_eq!(&c[..16], b"BCV2\x02\0\x01\0\x01\0\x01\0\x24\0\0\0");
        assert_eq!(&c[16..28], &[48, 0, 8, 0, 128, 0, 130, 0, 64, 0, 0, 0]);
        assert_eq!(&c[28..40], &[0x88, 0x13, 0, 0, 0, 0x20, 0, 0, 0xBA, 0x04, 0, 0]);
        for (range, byte) in [(40..56, 0x11), (56..72, 0x22), (72..88, 0x33), (88..120, 0x44), (120..152, 0x55), (152..192, 0)] {
            assert!(c[range].iter().all(|&b| b == byte));
        }

        let (header, entries) = segment();
        let s = encode_segment_meta(&header, &entries).unwrap();
        assert_eq!(&s[..8], b"BSEG\x02\0\0\0");
        assert_eq!(s[8..24], header.seg_uid.0.to_le_bytes());
        assert_eq!(s[24..216], c);
        assert_eq!(s[216..220], 3u32.to_le_bytes());
        assert_eq!(s[220..228], (3 * 8192u64).to_le_bytes());
        assert_eq!(s[228..232], crc32c(&s[..228]).to_le_bytes());
        let e = &s[4096 + 32..4096 + 64];
        assert_eq!(e[..8], 9u64.to_le_bytes());
        assert_eq!(e[8..12], 41u32.to_le_bytes());
        assert_eq!(e[12..16], [63, 0, 0, 0]);
        assert_eq!(e[16..24], 8192u64.to_le_bytes());
        assert_eq!(e[24..28], entries[1].page_crc32c.to_le_bytes());

        let m = manifest();
        let b = encode_checkpoint_header_block(&m).unwrap();
        assert_eq!(&b[..8], b"BCKP\x02\0\x03\x01");
        assert_eq!(b[8..16], 12u64.to_le_bytes());
        assert_eq!(b[16..24], 11u64.to_le_bytes());
        assert_eq!(b[24..32], m.created_unix_ms.to_le_bytes());
        assert_eq!(b[32..36], 150u32.to_le_bytes());
        assert_eq!(b[36..40], 3u32.to_le_bytes());
        assert_eq!(b[40..44], [22, 0, 0, 0]);
        assert_eq!(b[44..52], 5000u64.to_le_bytes());
        assert_eq!(b[52..56], m.mutable_state_crc32c.to_le_bytes());
        assert_eq!(b[56..60], 4096u32.to_le_bytes());
        assert_eq!(b[60..92], token_stream_sha256(&m.committed_tokens));
        assert_eq!(b[192..384], c);
        assert_eq!(b[REFS..REFS + 16], 77u128.to_le_bytes());
        assert_eq!(b[TOKENS + 4..TOKENS + 8], 7u32.to_le_bytes());
        assert_eq!(b[SAMPLER..SAMPLER + 4], ((LOGICAL - SAMPLER) as u32).to_le_bytes());
    }

    #[test]
    fn segment_round_trip() {
        let c = compat();
        assert_eq!(BareCompatSpec::decode(&c.encode().unwrap()).unwrap(), c);
        let (header, entries) = segment();
        assert_eq!(SegmentHeader::decode(&header.encode().unwrap()).unwrap(), header);
        let meta = encode_segment_meta(&header, &entries).unwrap();
        assert_eq!(decode_segment_meta(&meta).unwrap(), (header, entries.clone()));
        for (entry, slot) in entries.iter().zip(0..) {
            entry.verify_page(&page(slot), &c).unwrap();
        }

        let small = BareCompatSpec { stored_page_bytes: 4096, raw_page_bytes: 4096, ..compat() };
        let full = SegmentHeader { seg_uid: SegUid(1), compat: small, page_count: MAX_SEG_PAGES as u32 };
        let entries: Vec<_> = (0..MAX_SEG_PAGES as u32)
            .map(|s| SegmentPageEntry::new(CkptId(1), s, 64, s, &full.compat, &[0; 4096]).unwrap())
            .collect();
        let meta = encode_segment_meta(&full, &entries).unwrap();
        assert_eq!(decode_segment_meta(&meta).unwrap(), (full, entries));
    }

    #[test]
    fn checkpoint_round_trip() {
        let full = manifest();
        let minimal = CheckpointManifest {
            recorded_tier: ContextOnly,
            ckpt_id: CkptId(1),
            parent_ckpt_id: None,
            page_refs: vec![],
            committed_tokens: vec![3],
            sampler: None,
            mutable_state_bytes: 0,
            mutable_state_crc32c: 0,
            ..manifest()
        };
        // 928 tokens end exactly at 4096, so there is no padding; one more needs a new page.
        let exact = CheckpointManifest { committed_tokens: vec![1; 928], ..minimal.clone() };
        let over = CheckpointManifest { committed_tokens: vec![1; 929], ..minimal.clone() };
        for (m, state, header_bytes) in
            [(full, state(), 4096), (minimal, vec![], 4096), (exact, vec![], 4096), (over, vec![], 8192)]
        {
            let file = encode_checkpoint_file(&m, &state).unwrap();
            assert_eq!(file.len(), header_bytes + state.len().next_multiple_of(4096));
            assert_eq!(peek_header_block_bytes(&file).unwrap(), header_bytes);
            assert_eq!(decode_checkpoint_file(&file).unwrap(), (m, state.as_slice()));
        }
    }

    #[test]
    fn wrong_magic_version_and_length() {
        type Decode = fn(&[u8]) -> Result<()>;
        let (header, entries) = segment();
        let cases: [(Vec<u8>, Decode); 3] = [
            (compat().encode().unwrap().to_vec(), |b| BareCompatSpec::decode(b).map(drop)),
            (encode_segment_meta(&header, &entries).unwrap(), |b| decode_segment_meta(b).map(drop)),
            (encode_checkpoint_file(&manifest(), &state()).unwrap(), |b| decode_checkpoint_file(b).map(drop)),
        ];
        for (good, decode) in cases {
            decode(&good).unwrap();
            for bit in 0..32 {
                let mut bad = good.clone();
                bad[bit / 8] ^= 1 << (bit % 8);
                assert_err!(decode(&bad), FormatError::BadMagic);
            }
            for bit in 32..48 {
                let mut bad = good.clone();
                bad[bit / 8] ^= 1 << (bit % 8);
                assert_err!(decode(&bad), FormatError::UnsupportedVersion);
            }
            assert_err!(decode(&good[..good.len() - 1]), FormatError::Truncated);
            assert_err!(decode(&[]), FormatError::Truncated);
            let mut long = good.clone();
            long.push(0);
            assert_err!(decode(&long), FormatError::TrailingBytes);
        }
    }

    #[test]
    fn reserved_bytes_must_be_zero() {
        let good = compat().encode().unwrap();
        for i in (26..28).chain(152..192) {
            let mut bad = good;
            bad[i] ^= 0x10;
            assert_err!(BareCompatSpec::decode(&bad), FormatError::NonZeroReserved, "compat {i}");
        }

        // Segment: flags, embedded compat, header tail, entry flags and tail, unused entries.
        let (header, entries) = segment();
        let good = encode_segment_meta(&header, &entries).unwrap();
        let used_end = 4096 + 3 * 32;
        let entry_reserved = (0..3).flat_map(|s| [14, 15, 28, 29, 30, 31].map(|o| 4096 + s * 32 + o));
        let offsets = (6..8).chain(50..52).chain(176..216).chain(232..4096).chain(entry_reserved).chain(used_end..36_864);
        for i in offsets {
            let mut bad = good.clone();
            bad[i] ^= 0x10;
            assert_err!(decode_segment_meta(&bad), FormatError::NonZeroReserved, "segment {i}");
            // A valid CRC does not excuse it.
            reseal_segment(&mut bad);
            assert_err!(decode_segment_meta(&bad), FormatError::NonZeroReserved, "resealed segment {i}");
        }

        // Checkpoint reserved bytes at fixed offsets, with and without valid digests.
        let good = encode_checkpoint_header_block(&manifest()).unwrap();
        for i in [7, 42, 43].into_iter().chain(128..192).chain(218..220).chain(344..384) {
            let mut bad = good.clone();
            bad[i] ^= 0x10;
            assert_err!(decode_checkpoint_header_block(&bad), FormatError::NonZeroReserved, "ckpt {i}");
            reseal(&mut bad);
            assert_err!(decode_checkpoint_header_block(&bad), FormatError::NonZeroReserved, "resealed ckpt {i}");
        }
        // These sit behind counts that only the CRC authenticates, so the CRC speaks first.
        let ref_reserved = (0..3).flat_map(|p| [22, 23, 28, 29, 30, 31].map(|o| REFS + p * 32 + o));
        let sampler_reserved = [7].into_iter().chain(56..64).map(|o| SAMPLER + o);
        for i in ref_reserved.chain(sampler_reserved).chain(LOGICAL..4096) {
            let mut bad = good.clone();
            bad[i] ^= 0x10;
            assert_err!(decode_checkpoint_header_block(&bad), FormatError::CrcMismatch, "ckpt {i}");
            reseal(&mut bad);
            assert_err!(decode_checkpoint_header_block(&bad), FormatError::NonZeroReserved, "resealed ckpt {i}");
        }

        let file = encode_checkpoint_file(&manifest(), &state()).unwrap();
        for i in 4096 + 5000..file.len() {
            let mut bad = file.clone();
            bad[i] ^= 0x10;
            assert_err!(decode_checkpoint_file(&bad), FormatError::NonZeroReserved, "state padding {i}");
        }
    }

    #[test]
    fn segment_bit_flips_are_rejected() {
        let (header, entries) = segment();
        let good = encode_segment_meta(&header, &entries).unwrap();
        // Everything the header CRC covers after magic, version and flags, except the
        // reserved compat bytes, plus the CRC itself.
        for i in (8..232).filter(|i| !(50..52).contains(i) && !(176..216).contains(i)) {
            for bit in 0..8 {
                let mut bad = good.clone();
                bad[i] ^= 1 << bit;
                assert_err!(decode_segment_meta(&bad), FormatError::CrcMismatch, "byte {i} bit {bit}");
            }
        }

        // Index entries: out-of-range values already fail decoding; every flip that decodes
        // must fail the page CRC.
        for slot in 0..3usize {
            for o in (0..28).filter(|o| !(14..16).contains(o)) {
                for bit in 0..8 {
                    let mut bad = good.clone();
                    bad[4096 + slot * 32 + o] ^= 1 << bit;
                    match decode_segment_meta(&bad) {
                        Ok((h, e)) => {
                            let result = e[slot].verify_page(&page(slot as u32), &h.compat);
                            assert_err!(result, FormatError::CrcMismatch, "slot {slot} byte {o} bit {bit}");
                        }
                        Err(FormatError::InvalidField(name)) => {
                            assert!(matches!((o, name), (12..14, "valid_tokens") | (16..24, "rel_offset")), "{o} {name}");
                        }
                        Err(e) => panic!("slot {slot} byte {o} bit {bit}: {e}"),
                    }
                    assert!(!(16..24).contains(&o) || decode_segment_meta(&bad).is_err());
                }
            }
        }

        for i in (0..8192).step_by(97) {
            let mut bad = page(1);
            bad[i] ^= 1 << (i % 8);
            assert_err!(entries[1].verify_page(&bad, &header.compat), FormatError::CrcMismatch);
        }
        assert_err!(entries[1].verify_page(&page(1)[1..], &header.compat), FormatError::Truncated);
    }

    #[test]
    fn checkpoint_bit_flips_are_rejected() {
        let good = encode_checkpoint_header_block(&manifest()).unwrap();
        let reserved = |i: usize| matches!(i, 42..44 | 128..192 | 218..220 | 344..384);
        for i in (6..LOGICAL).filter(|&i| !reserved(i)) {
            for bit in 0..8 {
                if i == 7 && bit > 0 {
                    continue;
                }
                let mut bad = good.clone();
                bad[i] ^= 1 << bit;
                assert_err!(decode_checkpoint_header_block(&bad), FormatError::CrcMismatch, "byte {i} bit {bit}");
            }
        }

        // With the CRC recomputed, the manifest digest still catches in-range changes to the
        // header (timestamp), compat, page refs, tokens and sampler.
        for i in [24, 92, 192 + 40, REFS, TOKENS, SAMPLER + 8] {
            let mut bad = good.clone();
            bad[i] ^= 1 << 1;
            reseal_crc(&mut bad);
            assert_err!(decode_checkpoint_header_block(&bad), FormatError::Sha256Mismatch, "byte {i}");
        }
        // With both recomputed, the token digest still pins the token stream.
        for i in [60, TOKENS] {
            let mut bad = good.clone();
            bad[i] ^= 1;
            reseal(&mut bad);
            assert_err!(decode_checkpoint_header_block(&bad), FormatError::Sha256Mismatch, "byte {i}");
        }

        let file = encode_checkpoint_file(&manifest(), &state()).unwrap();
        for i in 0..5000 {
            let mut bad = file.clone();
            bad[4096 + i] ^= 1 << (i % 8);
            assert_err!(decode_checkpoint_file(&bad), FormatError::CrcMismatch, "state byte {i}");
        }
    }

    #[test]
    fn hostile_checkpoint_counts_are_rejected() {
        let good = encode_checkpoint_header_block(&manifest()).unwrap();
        let patched = |offset: usize, bytes: &[u8]| {
            let mut bad = good.clone();
            bad[offset..offset + bytes.len()].copy_from_slice(bytes);
            reseal(&mut bad);
            decode_checkpoint_header_block(&bad)
        };
        let max = u32::MAX.to_le_bytes();
        assert_err!(patched(6, &[0]), FormatError::InvalidField("recorded_tier"));
        assert_err!(patched(6, &[4]), FormatError::InvalidField("recorded_tier"));
        assert_err!(patched(8, &[0; 16]), FormatError::InvalidField("ckpt_id"));
        assert_err!(patched(16, &12u64.to_le_bytes()), FormatError::InvalidField("parent_ckpt_id"));
        assert_err!(patched(32, &[0; 4]), FormatError::InvalidField("committed_tokens"));
        assert_err!(patched(32, &max), FormatError::InvalidField("committed_tokens"));
        assert_err!(patched(32, &MAX_COMMITTED_TOKENS.to_le_bytes()), FormatError::Truncated);
        assert_err!(patched(36, &max), FormatError::Truncated);
        assert_err!(patched(56, &4095u32.to_le_bytes()), FormatError::InvalidField("header_block_bytes"));
        assert_err!(patched(56, &8192u32.to_le_bytes()), FormatError::Truncated);
        assert_err!(patched(56, &0u32.to_le_bytes()), FormatError::TrailingBytes);
        assert_err!(patched(REFS, &[0; 16]), FormatError::InvalidField("seg_uid"));
        assert_err!(patched(REFS + 16, &1024u32.to_le_bytes()), FormatError::InvalidField("slot_idx"));
        assert_err!(patched(REFS + 20, &65u16.to_le_bytes()), FormatError::InvalidField("valid_tokens"));
        assert_err!(patched(REFS + 20, &0u16.to_le_bytes()), FormatError::InvalidField("valid_tokens"));
        assert_err!(patched(SAMPLER, &max), FormatError::Truncated);

        // An extra page of padding is not canonical, even with valid digests.
        let mut long = good.clone();
        long.resize(8192, 0);
        long[56..60].copy_from_slice(&8192u32.to_le_bytes());
        reseal(&mut long);
        assert_err!(decode_checkpoint_header_block(&long), FormatError::InvalidField("header_block_bytes"));

        // A huge mutable state size must not overflow.
        let m = CheckpointManifest { mutable_state_bytes: u64::MAX, ..manifest() };
        assert_err!(verify_mutable_state_payload(&m, &[]), FormatError::Truncated);
    }

    #[test]
    fn encoders_reject_invalid_values() {
        type Edit = fn(&mut BareCompatSpec);
        let bad: [(Edit, &str); 14] = [
            (|c| c.quant_flags = 1 << 6, "quant_flags"),
            (|c| c.num_global_layers = 0, "num_global_layers"),
            (|c| c.num_global_layers = 513, "num_global_layers"),
            (|c| c.num_kv_heads = 0, "num_kv_heads"),
            (|c| c.num_kv_heads = 257, "num_kv_heads"),
            (|c| c.head_dim_k = 2049, "head_dim_k"),
            (|c| c.head_dim_v = 0, "head_dim_v"),
            (|c| c.page_tokens = 0, "page_tokens"),
            (|c| c.page_tokens = 1025, "page_tokens"),
            (|c| c.raw_page_bytes = 0, "raw_page_bytes"),
            (|c| c.stored_page_bytes = 8191, "stored_page_bytes"),
            (|c| c.stored_page_bytes = 4096, "stored_page_bytes"),
            (|c| c.stored_page_bytes = 0, "stored_page_bytes"),
            (|c| c.stored_page_bytes = MAX_STORED_PAGE_BYTES + 4096, "stored_page_bytes"),
        ];
        for (edit, field) in bad {
            let mut c = compat();
            edit(&mut c);
            assert!(matches!(c.encode(), Err(FormatError::InvalidField(f)) if f == field), "{field}");
        }
        for (offset, last_valid) in [(6, 5u16), (8, 4), (10, 2)] {
            for value in [0, last_valid + 1] {
                let mut b = compat().encode().unwrap();
                b[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
                assert_err!(BareCompatSpec::decode(&b), FormatError::InvalidField(_));
            }
        }

        let (header, entries) = segment();
        assert_err!(encode_segment_meta(&header, &entries[..2]), FormatError::InvalidField("page_count"));
        for page_count in [0, 1025] {
            assert_err!(SegmentHeader { page_count, ..header.clone() }.encode(), FormatError::InvalidField("page_count"));
        }
        assert_err!(SegmentHeader { seg_uid: SegUid(0), ..header.clone() }.encode(), FormatError::InvalidField("seg_uid"));
        assert_err!(entries[1].encode(0, &header.compat), FormatError::InvalidField("rel_offset"));
        let orphan = SegmentPageEntry { origin_ckpt_id: CkptId(0), ..entries[0].clone() };
        assert_err!(orphan.encode(0, &header.compat), FormatError::InvalidField("origin_ckpt_id"));
        let mut meta = encode_segment_meta(&header, &entries).unwrap();
        meta[220] ^= 1;
        reseal_segment(&mut meta);
        assert_err!(decode_segment_meta(&meta), FormatError::InvalidField("payload_bytes"));

        let m = CheckpointManifest { parent_ckpt_id: Some(CkptId(0)), ..manifest() };
        assert_err!(encode_checkpoint_header_block(&m), FormatError::InvalidField("parent_ckpt_id"));
        let m = CheckpointManifest { committed_tokens: vec![], ..manifest() };
        assert_err!(encode_checkpoint_header_block(&m), FormatError::InvalidField("committed_tokens"));
        assert_err!(encode_checkpoint_file(&manifest(), &[1; 5000]), FormatError::CrcMismatch);
    }

    #[test]
    fn sampler_round_trip() {
        let off = SamplerWire {
            rng_algo: RngAlgo::GreedyNone,
            rng_state: 0,
            initial_seed: None,
            history_enabled: false,
            prompt_only_tokens: vec![],
            generated_tokens: vec![],
            ..sampler()
        };
        let seed_zero = SamplerWire { initial_seed: Some(0), ..sampler() };
        for s in [sampler(), off, seed_zero] {
            let bytes = encode_sampler_wire(&s).unwrap();
            assert_eq!(decode_sampler_wire(&bytes).unwrap(), s);
            assert_err!(decode_sampler_wire(&bytes[..bytes.len() - 1]), FormatError::Truncated);
            let mut long = bytes;
            long.push(0);
            assert_err!(decode_sampler_wire(&long), FormatError::TrailingBytes);
        }
    }

    #[test]
    fn invalid_samplers_are_rejected() {
        let good = encode_sampler_wire(&sampler()).unwrap();
        let patched = |offset: usize, bytes: &[u8]| {
            let mut bad = good.clone();
            bad[offset..offset + bytes.len()].copy_from_slice(bytes);
            decode_sampler_wire(&bad)
        };
        assert_err!(patched(4, &[2]), FormatError::InvalidField("rng_algo"));
        assert_err!(patched(5, &[2]), FormatError::InvalidField("seed_present"));
        assert_err!(patched(5, &[0]), FormatError::InvalidField("initial_seed"));
        assert_err!(patched(6, &[2]), FormatError::InvalidField("history_enabled"));
        assert_err!(patched(6, &[0]), FormatError::InvalidField("history_enabled"));
        assert_err!(patched(7, &[1]), FormatError::NonZeroReserved);
        assert_err!(patched(63, &[1]), FormatError::NonZeroReserved);
        for (offset, name) in [(24, "temperature"), (28, "top_p"), (36, "presence_penalty"), (40, "repetition_penalty")] {
            for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let result = patched(offset, &v.to_bits().to_le_bytes());
                assert!(matches!(result, Err(FormatError::InvalidField(f)) if f == name), "{result:?}");
            }
        }
        assert_err!(patched(48, &u32::MAX.to_le_bytes()), FormatError::Truncated);
        assert_err!(patched(52, &3u32.to_le_bytes()), FormatError::TrailingBytes);
        // Tokens: prompt only [1, 5, 900], generated [0, 6, 901, MAX].
        assert_err!(patched(64, &9u32.to_le_bytes()), FormatError::InvalidField("prompt_only_tokens"));
        assert_err!(patched(64, &5u32.to_le_bytes()), FormatError::InvalidField("prompt_only_tokens"));
        assert_err!(patched(76, &7u32.to_le_bytes()), FormatError::InvalidField("generated_tokens"));
        assert_err!(patched(76, &6u32.to_le_bytes()), FormatError::InvalidField("generated_tokens"));
        assert_err!(patched(76, &1u32.to_le_bytes()), FormatError::InvalidField("token history overlap"));

        for s in [
            SamplerWire { prompt_only_tokens: vec![2, 1], ..sampler() },
            SamplerWire { generated_tokens: vec![7, 7], ..sampler() },
            SamplerWire { generated_tokens: vec![900], ..sampler() },
            SamplerWire { history_enabled: false, ..sampler() },
            SamplerWire { top_p_bits: f32::NAN.to_bits(), ..sampler() },
        ] {
            assert_err!(encode_sampler_wire(&s), FormatError::InvalidField(_));
        }
    }

    #[test]
    fn compatibility_matrix() {
        type Edit = fn(&mut BareCompatSpec);
        // Differences that forbid reusing KV state.
        let kv_breaking: [Edit; 15] = [
            |c| c.model_fingerprint[0] ^= 1,
            |c| c.adapter_fp = [0; 16],
            |c| c.drafter_fp = [0; 16],
            |c| c.arch_kind = ArchKind::Qwen35,
            |c| c.kv_format = KvFormat::Fp16,
            |c| c.exec_mode = ExecModeWire::Fast,
            |c| c.quant_flags ^= quant_flags::FP8_DENSE,
            |c| c.num_global_layers += 1,
            |c| c.num_kv_heads += 1,
            |c| c.head_dim_k += 1,
            |c| c.head_dim_v += 1,
            |c| c.page_tokens += 1,
            |c| c.raw_page_bytes += 1,
            |c| c.stored_page_bytes += 4096,
            |c| c.layout_sha256[31] ^= 1,
        ];
        // Differences that only forbid bitwise continuation.
        let build_only: [Edit; 2] = [|c| c.runtime_build_sha256[0] ^= 1, |c| c.sm_arch_code = 0];

        let saved = compat();
        let tiers = [ContextOnly, KvRestore, BitwiseContinuation];
        let cases = std::iter::once((None, true, true))
            .chain(build_only.map(|e| (Some(e), true, false)))
            .chain(kv_breaking.map(|e| (Some(e), false, false)));
        for (edit, kv_ok, bitwise_ok) in cases {
            let mut runtime = saved.clone();
            if let Some(edit) = edit {
                edit(&mut runtime);
                assert_ne!(runtime, saved);
            }
            for recorded in tiers {
                for fallback in [false, true] {
                    let eval = |min| evaluate_compatibility(&saved, recorded, &runtime, min, fallback).ok();
                    let kv = if kv_ok && recorded >= KvRestore {
                        Some(KvRestore)
                    } else {
                        fallback.then_some(ContextOnly)
                    };
                    let bitwise = (bitwise_ok && recorded == BitwiseContinuation).then_some(BitwiseContinuation);
                    assert_eq!(eval(ContextOnly), Some(ContextOnly));
                    assert_eq!(eval(KvRestore), kv, "{recorded:?} {fallback} {runtime:?}");
                    assert_eq!(eval(BitwiseContinuation), bitwise, "{recorded:?} {fallback} {runtime:?}");
                }
            }
        }

        // Identical FAST specs can share KV but never promise bitwise continuation.
        let fast = BareCompatSpec { exec_mode: ExecModeWire::Fast, ..compat() };
        assert_eq!(evaluate_compatibility(&fast, BitwiseContinuation, &fast, KvRestore, false).unwrap(), KvRestore);
        let bitwise = evaluate_compatibility(&fast, BitwiseContinuation, &fast, BitwiseContinuation, true);
        assert_err!(bitwise, FormatError::Incompatible { .. });

        let other = BareCompatSpec { adapter_fp: [0; 16], ..compat() };
        let error = evaluate_compatibility(&saved, KvRestore, &other, KvRestore, false).unwrap_err();
        assert!(error.to_string().contains("adapter_fp"), "{error}");
    }
}
