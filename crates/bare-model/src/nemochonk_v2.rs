//! NemoChonk side of the `.bssd` v2 cache.
//!
//! Full 64-token pages carry every target DSA KV row and indexer-K row. GDP
//! recurrent state, the partial tail, and optional MTP planes travel as one
//! mutable-state payload. Restore always commits VMM granules before scatter.

use sha2::{Digest, Sha256};

use crate::nemochonk_cache::checkpoint_fingerprint;
use crate::nemochonk_config::NemoChonkConfig;
use crate::nemochonk_kv::{
    NemoChonkGdpSnapshot, NemoChonkGdpStates, NemoChonkKvLayout, NemoChonkKvSlabs,
    NEMOCHONK_PAGE_TOKENS,
};
use crate::prefix_cache::ssd_cache::format::{
    quant_flags, ArchKind, BareCompatSpec, ExecModeWire, KvFormat, LeReader, LeWriter, SamplerWire,
    PAGE_ALIGN,
};
use crate::prefix_cache::ssd_cache::page_state::{PageMetaTable, ScopedPageId};
use crate::prefix_cache::ssd_cache::sampler_bridge::runtime_build_sha256;

pub use crate::prefix_cache::ssd_cache::v2_store::HybridPageSource;

/// Bump whenever the mutable-state encoding or the page byte order changes.
pub const MUTABLE_STATE_VERSION: u32 = 1;
const MUTABLE_STATE_MAGIC: &[u8; 4] = b"NCMS";
/// ```text
/// 0   [u8; 4]  magic "NCMS"          18  [u8; 6] reserved
/// 4   u32      version               24  [u8; 32] checkpoint fingerprint
/// 8   u64      pos                   56  u64 payload bytes after this header
/// 16  u16      tail_kv_tokens
/// ```
pub const MUTABLE_STATE_HEADER_BYTES: usize = 64;
const LAYOUT_DOMAIN: &[u8] = b"BARE-NEMOCHONK-BSSD-V2-LAYOUT\0";

const _: () = assert!(cfg!(target_endian = "little"));

fn product(factors: &[usize]) -> Result<usize, String> {
    factors
        .iter()
        .try_fold(1usize, |size, &n| size.checked_mul(n))
        .ok_or_else(|| "NemoChonk v2 state size overflow".into())
}

fn expect_eq<T: PartialEq + std::fmt::Display>(what: &str, got: T, want: T) -> Result<(), String> {
    if got == want {
        Ok(())
    } else {
        Err(format!("NemoChonk v2 {what}: got {got}, expected {want}"))
    }
}

/// Compatibility inputs the layout cannot supply.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NemoChonkCompatIdentity {
    /// [`ExecModeWire::Fast`] with the fast indexer. [`ExecModeWire::Exact`] otherwise, for the
    /// FP8 modes too: a restored state continues bit for bit in the mode that saved it, and the
    /// fingerprint keeps other modes from loading it.
    pub exec_mode: ExecModeWire,
    pub fp8_trunk: bool,
    pub fp8_gdp: bool,
    pub sm_arch_code: u32,
    pub adapter_fp: [u8; 16],
    pub runtime_build_sha256: [u8; 32],
}

impl NemoChonkCompatIdentity {
    pub fn cpu_exact(fp8_trunk: bool) -> Self {
        Self {
            exec_mode: ExecModeWire::Exact,
            fp8_trunk,
            fp8_gdp: false,
            sm_arch_code: 0,
            adapter_fp: [0; 16],
            runtime_build_sha256: runtime_build_sha256(),
        }
    }
}

/// Device transfers used by the v2 adapter. GPU slabs and the CPU fake both implement this.
pub trait NemoChonkStateDevice {
    fn layout(&self) -> &NemoChonkKvLayout;
    fn fingerprint(&self) -> [u8; 32];
    fn commit_through(&mut self, token_count: usize) -> Result<(), String>;
    fn mapped_tokens(&self) -> usize;
    fn read_plane(
        &self,
        plane: usize,
        start_token: usize,
        tokens: usize,
        dst: &mut [u8],
    ) -> Result<(), String>;
    fn write_plane(
        &mut self,
        plane: usize,
        start_token: usize,
        tokens: usize,
        src: &[u8],
    ) -> Result<(), String>;
    fn snapshot_gdp(&self) -> Result<NemoChonkGdpSnapshot, String>;
    fn restore_gdp(&mut self, snap: &NemoChonkGdpSnapshot) -> Result<(), String>;
}

/// Live GPU slabs plus GDP buffers.
pub struct NemoChonkGpuDevice<'a> {
    slabs: &'a mut NemoChonkKvSlabs,
    gdp: &'a mut NemoChonkGdpStates,
    fingerprint: [u8; 32],
}

impl<'a> NemoChonkGpuDevice<'a> {
    pub fn new(
        slabs: &'a mut NemoChonkKvSlabs,
        gdp: &'a mut NemoChonkGdpStates,
        fingerprint: [u8; 32],
    ) -> Self {
        Self {
            slabs,
            gdp,
            fingerprint,
        }
    }
}

impl NemoChonkStateDevice for NemoChonkGpuDevice<'_> {
    fn layout(&self) -> &NemoChonkKvLayout {
        self.slabs.layout()
    }

    fn fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }

    fn commit_through(&mut self, token_count: usize) -> Result<(), String> {
        self.slabs.commit_through(token_count)
    }

    fn mapped_tokens(&self) -> usize {
        self.slabs.committed_tokens()
    }

    fn read_plane(
        &self,
        plane: usize,
        start_token: usize,
        tokens: usize,
        dst: &mut [u8],
    ) -> Result<(), String> {
        let row = plane_row(self.layout(), plane)?;
        expect_eq("plane read bytes", dst.len(), product(&[tokens, row])?)?;
        if tokens == 0 {
            return Ok(());
        }
        ensure_mapped(self.mapped_tokens(), start_token, tokens)?;
        let ptr = self
            .slabs
            .plane_device_ptr(plane)
            .ok_or("invalid NemoChonk plane")?;
        let offset = product(&[start_token, row])? as u64;
        bare_cuda::copy_from_device_sync(dst, ptr + offset).map_err(|e| e.to_string())
    }

    fn write_plane(
        &mut self,
        plane: usize,
        start_token: usize,
        tokens: usize,
        src: &[u8],
    ) -> Result<(), String> {
        let row = plane_row(self.layout(), plane)?;
        expect_eq("plane write bytes", src.len(), product(&[tokens, row])?)?;
        if tokens == 0 {
            return Ok(());
        }
        ensure_mapped(self.mapped_tokens(), start_token, tokens)?;
        let ptr = self
            .slabs
            .plane_device_ptr(plane)
            .ok_or("invalid NemoChonk plane")?;
        let offset = product(&[start_token, row])? as u64;
        bare_cuda::copy_to_device_sync(ptr + offset, src).map_err(|e| e.to_string())
    }

    fn snapshot_gdp(&self) -> Result<NemoChonkGdpSnapshot, String> {
        self.gdp.snapshot_to()
    }

    fn restore_gdp(&mut self, snap: &NemoChonkGdpSnapshot) -> Result<(), String> {
        self.gdp.restore_from(snap)
    }
}

fn plane_row(layout: &NemoChonkKvLayout, plane: usize) -> Result<usize, String> {
    layout
        .plane_row_bytes()
        .get(plane)
        .copied()
        .ok_or_else(|| format!("NemoChonk plane {plane} is out of range"))
}

fn ensure_mapped(mapped: usize, start: usize, tokens: usize) -> Result<(), String> {
    let end = start
        .checked_add(tokens)
        .ok_or_else(|| "NemoChonk plane range overflow".to_string())?;
    if end > mapped {
        Err(format!(
            "NemoChonk write/read of tokens {start}..{end} exceeds mapped {mapped}"
        ))
    } else {
        Ok(())
    }
}

fn layout_sha256(layout: &NemoChonkKvLayout, fingerprint: &[u8; 32]) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(LAYOUT_DOMAIN);
    hash.update(MUTABLE_STATE_VERSION.to_le_bytes());
    hash.update(fingerprint);
    for n in [
        layout.num_dsa,
        layout.num_gdp,
        layout.head_dim,
        layout.index_head_dim,
        layout.kv_row_bytes,
        layout.idx_row_bytes,
        layout.mtp_kv_row_bytes,
        layout.mtp_idx_row_bytes,
        layout.conv_state_bytes,
        layout.ssm_state_bytes,
        NEMOCHONK_PAGE_TOKENS,
        usize::from(layout.include_mtp),
        usize::from(layout.fp8_kv_cache),
        usize::from(layout.fp8_indexer),
    ] {
        hash.update((n as u64).to_le_bytes());
    }
    hash.finalize().into()
}

/// Unpadded bytes of one stored page.
pub fn nemochonk_raw_page_bytes(layout: &NemoChonkKvLayout) -> Result<u32, String> {
    u32::try_from(layout.raw_page_bytes()?).map_err(|_| "NemoChonk v2 page does not fit in u32".into())
}

pub fn nemochonk_staging_bytes(layout: &NemoChonkKvLayout) -> Result<usize, String> {
    nemochonk_raw_page_bytes(layout)?
        .checked_next_multiple_of(PAGE_ALIGN as u32)
        .map(|bytes| bytes as usize)
        .ok_or_else(|| "NemoChonk v2 stored page does not fit in u32".into())
}

pub fn nemochonk_compat_spec(
    cfg: &NemoChonkConfig,
    layout: &NemoChonkKvLayout,
    identity: &NemoChonkCompatIdentity,
) -> Result<BareCompatSpec, String> {
    let (trunk, gdp) = (identity.fp8_trunk, identity.fp8_gdp);
    let fast_indexer = identity.exec_mode == ExecModeWire::Fast;
    let fingerprint =
        checkpoint_fingerprint(cfg, trunk, gdp, fast_indexer, layout.include_mtp);
    let mut model_fingerprint = [0u8; 16];
    model_fingerprint.copy_from_slice(&fingerprint[..16]);
    let mut quant = 0u32;
    if trunk || gdp {
        quant |= quant_flags::FP8_DENSE;
    }
    if layout.include_mtp {
        quant |= quant_flags::HAS_DRAFTER;
    }
    let mut drafter_fp = [0u8; 16];
    if layout.include_mtp {
        drafter_fp.copy_from_slice(&fingerprint[16..]);
    }
    let narrow = |name: &str, n: usize| {
        u16::try_from(n).map_err(|_| format!("NemoChonk v2 {name} {n} does not fit in u16"))
    };
    let spec = BareCompatSpec {
        // The on-disk arch enum has no NemoChonk variant yet; layout_sha256 and the
        // checkpoint fingerprint uniquely identify this family.
        arch_kind: ArchKind::Qwen4Moe,
        kv_format: if layout.fp8_kv_cache {
            KvFormat::Fp8E4m3
        } else {
            KvFormat::Bf16
        },
        exec_mode: identity.exec_mode,
        quant_flags: quant,
        num_global_layers: narrow("num_dsa", layout.num_dsa)?,
        num_kv_heads: 1,
        head_dim_k: narrow("head_dim", layout.head_dim)?,
        head_dim_v: narrow("head_dim", layout.head_dim)?,
        page_tokens: NEMOCHONK_PAGE_TOKENS as u16,
        raw_page_bytes: nemochonk_raw_page_bytes(layout)?,
        stored_page_bytes: nemochonk_staging_bytes(layout)? as u32,
        sm_arch_code: identity.sm_arch_code,
        model_fingerprint,
        adapter_fp: identity.adapter_fp,
        drafter_fp,
        layout_sha256: layout_sha256(layout, &fingerprint),
        runtime_build_sha256: identity.runtime_build_sha256,
    };
    spec.validate().map_err(|e| e.to_string())?;
    Ok(spec)
}

fn tail_tokens(pos: usize) -> u16 {
    (pos % NEMOCHONK_PAGE_TOKENS) as u16
}

fn mutable_payload_bytes(layout: &NemoChonkKvLayout, pos: usize) -> Result<usize, String> {
    let tail = tail_tokens(pos) as usize;
    let mut total = layout.gdp_state_bytes;
    total = total
        .checked_add(product(&[layout.num_dsa, tail, layout.kv_row_bytes])?)
        .and_then(|n| n.checked_add(product(&[layout.num_dsa, tail, layout.idx_row_bytes]).ok()?))
        .ok_or_else(|| "NemoChonk v2 tail size overflow".to_string())?;
    if layout.include_mtp {
        total = total
            .checked_add(product(&[pos, layout.mtp_kv_row_bytes])?)
            .and_then(|n| n.checked_add(product(&[pos, layout.mtp_idx_row_bytes]).ok()?))
            .ok_or_else(|| "NemoChonk v2 MTP size overflow".to_string())?;
    }
    Ok(total)
}

pub fn nemochonk_mutable_state_bytes(layout: &NemoChonkKvLayout, pos: usize) -> Result<usize, String> {
    mutable_payload_bytes(layout, pos)?
        .checked_add(MUTABLE_STATE_HEADER_BYTES)
        .ok_or_else(|| "NemoChonk v2 mutable state size overflow".into())
}

fn check_restore_shape(
    tokens: usize,
    full_page_count: usize,
    tail_kv_tokens: u16,
    max_seq_len: usize,
) -> Result<(), String> {
    let tail = tail_kv_tokens as usize;
    if tail >= NEMOCHONK_PAGE_TOKENS {
        return Err(format!(
            "NemoChonk v2 tail of {tail} tokens fills a {NEMOCHONK_PAGE_TOKENS}-token page"
        ));
    }
    let rows = product(&[full_page_count, NEMOCHONK_PAGE_TOKENS])?
        .checked_add(tail)
        .ok_or("NemoChonk v2 token count overflow")?;
    expect_eq("committed token count", tokens, rows)?;
    if rows == 0 {
        return Err("NemoChonk v2 checkpoint is empty".into());
    }
    if rows > max_seq_len {
        return Err(format!(
            "NemoChonk v2 checkpoint of {rows} tokens exceeds context {max_seq_len}"
        ));
    }
    Ok(())
}

struct PendingRestore {
    tokens: Vec<u32>,
    sampler: Option<SamplerWire>,
    pages_received: Vec<bool>,
    state_received: bool,
}

/// One conversation as a [`HybridPageSource`].
pub struct NemoChonkHybridAdapter<D> {
    device: D,
    cfg_fingerprint: [u8; 32],
    compat: BareCompatSpec,
    committed_tokens: Vec<u32>,
    sampler: Option<SamplerWire>,
    meta: PageMetaTable,
    pending: Option<PendingRestore>,
}

impl<D: NemoChonkStateDevice> NemoChonkHybridAdapter<D> {
    pub fn new(
        device: D,
        cfg: &NemoChonkConfig,
        identity: &NemoChonkCompatIdentity,
        committed_tokens: Vec<u32>,
        meta: PageMetaTable,
    ) -> Result<Self, String> {
        let layout = device.layout().clone();
        expect_eq(
            "page slots",
            meta.len(),
            layout.max_seq_len.div_ceil(NEMOCHONK_PAGE_TOKENS),
        )?;
        if committed_tokens.len() > layout.max_seq_len {
            return Err("NemoChonk v2 committed tokens exceed max_seq_len".into());
        }
        let compat = nemochonk_compat_spec(cfg, &layout, identity)?;
        Ok(Self {
            cfg_fingerprint: device.fingerprint(),
            device,
            compat,
            committed_tokens,
            sampler: None,
            meta,
            pending: None,
        })
    }

    pub fn set_sampler(&mut self, sampler: Option<SamplerWire>) {
        self.sampler = sampler;
    }

    pub fn set_committed_tokens(&mut self, tokens: Vec<u32>) {
        self.committed_tokens = tokens;
    }

    pub fn device(&self) -> &D {
        &self.device
    }

    pub fn device_mut(&mut self) -> &mut D {
        &mut self.device
    }

    pub fn into_device(self) -> D {
        self.device
    }

    pub fn into_page_meta(self) -> PageMetaTable {
        self.meta
    }

    pub fn invalidate_from_pos(&mut self, pos: usize) {
        for slot in pos / NEMOCHONK_PAGE_TOKENS..self.meta.len() {
            let _ = self.meta.bump_slot(slot as u32);
        }
    }

    pub fn invalidate_all(&mut self) {
        self.meta.reset_all();
    }

    fn pos(&self) -> usize {
        self.pending
            .as_ref()
            .map_or(self.committed_tokens.len(), |p| p.tokens.len())
    }

    fn gather_page_bytes(&self, logical_page: usize, dst: &mut [u8]) -> Result<(), String> {
        let layout = self.device.layout();
        let start = logical_page * NEMOCHONK_PAGE_TOKENS;
        let mut at = 0usize;
        for plane in 0..layout.num_dsa {
            let row = layout.kv_row_bytes;
            let n = NEMOCHONK_PAGE_TOKENS * row;
            self.device
                .read_plane(plane, start, NEMOCHONK_PAGE_TOKENS, &mut dst[at..at + n])?;
            at += n;
        }
        for dsa in 0..layout.num_dsa {
            let plane = layout.num_dsa + dsa;
            let row = layout.idx_row_bytes;
            let n = NEMOCHONK_PAGE_TOKENS * row;
            self.device
                .read_plane(plane, start, NEMOCHONK_PAGE_TOKENS, &mut dst[at..at + n])?;
            at += n;
        }
        expect_eq("raw page bytes", at, layout.raw_page_bytes()?)
    }

    fn scatter_page_bytes(&mut self, logical_page: usize, src: &[u8]) -> Result<(), String> {
        let layout = self.device.layout().clone();
        let start = logical_page * NEMOCHONK_PAGE_TOKENS;
        let mut at = 0usize;
        for plane in 0..layout.num_dsa {
            let n = NEMOCHONK_PAGE_TOKENS * layout.kv_row_bytes;
            self.device
                .write_plane(plane, start, NEMOCHONK_PAGE_TOKENS, &src[at..at + n])?;
            at += n;
        }
        for dsa in 0..layout.num_dsa {
            let plane = layout.num_dsa + dsa;
            let n = NEMOCHONK_PAGE_TOKENS * layout.idx_row_bytes;
            self.device
                .write_plane(plane, start, NEMOCHONK_PAGE_TOKENS, &src[at..at + n])?;
            at += n;
        }
        expect_eq("raw page bytes", at, layout.raw_page_bytes()?)
    }

    fn pack_mutable(&self, dst: &mut [u8]) -> Result<(), String> {
        let layout = self.device.layout();
        let pos = self.pos();
        let total = nemochonk_mutable_state_bytes(layout, pos)?;
        expect_eq("mutable state buffer bytes", dst.len(), total)?;
        let mut w = LeWriter::with_capacity(MUTABLE_STATE_HEADER_BYTES);
        w.bytes(MUTABLE_STATE_MAGIC);
        w.u32(MUTABLE_STATE_VERSION);
        w.u64(pos as u64);
        w.u16(tail_tokens(pos));
        w.zero_to(24);
        w.bytes(&self.cfg_fingerprint);
        w.u64((total - MUTABLE_STATE_HEADER_BYTES) as u64);
        dst[..MUTABLE_STATE_HEADER_BYTES].copy_from_slice(&w.into_vec());
        let mut at = MUTABLE_STATE_HEADER_BYTES;
        let gdp = self.device.snapshot_gdp()?;
        gdp.check(layout)?;
        for conv in &gdp.conv {
            dst[at..at + conv.len()].copy_from_slice(conv);
            at += conv.len();
        }
        for ssm in &gdp.ssm {
            dst[at..at + ssm.len()].copy_from_slice(ssm);
            at += ssm.len();
        }
        let tail = tail_tokens(pos) as usize;
        let tail_start = pos - tail;
        if tail > 0 {
            for plane in 0..layout.num_dsa {
                let n = tail * layout.kv_row_bytes;
                self.device
                    .read_plane(plane, tail_start, tail, &mut dst[at..at + n])?;
                at += n;
            }
            for dsa in 0..layout.num_dsa {
                let plane = layout.num_dsa + dsa;
                let n = tail * layout.idx_row_bytes;
                self.device
                    .read_plane(plane, tail_start, tail, &mut dst[at..at + n])?;
                at += n;
            }
        }
        if layout.include_mtp {
            let kv_plane = layout.num_dsa * 2;
            let idx_plane = kv_plane + 1;
            let kv_n = pos * layout.mtp_kv_row_bytes;
            self.device
                .read_plane(kv_plane, 0, pos, &mut dst[at..at + kv_n])?;
            at += kv_n;
            let idx_n = pos * layout.mtp_idx_row_bytes;
            self.device
                .read_plane(idx_plane, 0, pos, &mut dst[at..at + idx_n])?;
            at += idx_n;
        }
        expect_eq("mutable payload end", at, total)
    }

    fn unpack_mutable(&mut self, src: &[u8]) -> Result<(), String> {
        let layout = self.device.layout().clone();
        let pos = self.pos();
        let wire = |e: crate::prefix_cache::ssd_cache::format::FormatError| {
            format!("NemoChonk v2 mutable state: {e}")
        };
        let mut r = LeReader::new(src);
        if r.bytes(4).map_err(wire)? != MUTABLE_STATE_MAGIC {
            return Err("NemoChonk v2 mutable state: bad magic".into());
        }
        expect_eq(
            "mutable state version",
            r.u32().map_err(wire)?,
            MUTABLE_STATE_VERSION,
        )?;
        expect_eq("mutable state pos", r.u64().map_err(wire)?, pos as u64)?;
        expect_eq(
            "mutable state tail_kv_tokens",
            r.u16().map_err(wire)?,
            tail_tokens(pos),
        )?;
        r.zeros(6).map_err(wire)?;
        let fingerprint = r.array::<32>().map_err(wire)?;
        if fingerprint != self.cfg_fingerprint {
            return Err("NemoChonk v2 checkpoint fingerprint mismatch".into());
        }
        let payload = nemochonk_mutable_state_bytes(&layout, pos)? - MUTABLE_STATE_HEADER_BYTES;
        expect_eq(
            "mutable state payload bytes",
            r.u64().map_err(wire)?,
            payload as u64,
        )?;
        expect_eq("mutable state remaining bytes", r.remaining(), payload)?;
        let mut gdp = NemoChonkGdpSnapshot::zeroed(&layout);
        for conv in &mut gdp.conv {
            let n = conv.len();
            conv.copy_from_slice(r.bytes(n).map_err(wire)?);
        }
        for ssm in &mut gdp.ssm {
            let n = ssm.len();
            ssm.copy_from_slice(r.bytes(n).map_err(wire)?);
        }
        self.device.restore_gdp(&gdp)?;
        let tail = tail_tokens(pos) as usize;
        let tail_start = pos - tail;
        if tail > 0 {
            for plane in 0..layout.num_dsa {
                let n = tail * layout.kv_row_bytes;
                self.device
                    .write_plane(plane, tail_start, tail, r.bytes(n).map_err(wire)?)?;
            }
            for dsa in 0..layout.num_dsa {
                let plane = layout.num_dsa + dsa;
                let n = tail * layout.idx_row_bytes;
                self.device
                    .write_plane(plane, tail_start, tail, r.bytes(n).map_err(wire)?)?;
            }
        }
        if layout.include_mtp {
            let kv_plane = layout.num_dsa * 2;
            let idx_plane = kv_plane + 1;
            let kv_n = pos * layout.mtp_kv_row_bytes;
            self.device
                .write_plane(kv_plane, 0, pos, r.bytes(kv_n).map_err(wire)?)?;
            let idx_n = pos * layout.mtp_idx_row_bytes;
            self.device
                .write_plane(idx_plane, 0, pos, r.bytes(idx_n).map_err(wire)?)?;
        }
        Ok(())
    }
}

impl<D: NemoChonkStateDevice> HybridPageSource for NemoChonkHybridAdapter<D> {
    fn compat_spec(&self) -> BareCompatSpec {
        self.compat.clone()
    }

    fn committed_tokens(&self) -> &[u32] {
        &self.committed_tokens
    }

    fn full_page_count(&self) -> usize {
        self.pos() / NEMOCHONK_PAGE_TOKENS
    }

    fn tail_kv_tokens(&self) -> u16 {
        tail_tokens(self.pos())
    }

    fn scoped_page_id(&self, logical_page: usize) -> Result<ScopedPageId, String> {
        if logical_page >= self.full_page_count() {
            return Err(format!(
                "NemoChonk v2 page {logical_page} is not a full page"
            ));
        }
        self.meta
            .current_id(logical_page as u32)
            .map_err(|e| e.to_string())
    }

    fn page_meta_table(&self) -> &PageMetaTable {
        &self.meta
    }

    fn page_meta_table_mut(&mut self) -> &mut PageMetaTable {
        &mut self.meta
    }

    fn gather_full_page(
        &self,
        logical_page: usize,
        expected_id: ScopedPageId,
        dst_aligned: &mut [u8],
    ) -> Result<(), String> {
        if self.pending.is_some() {
            return Err("NemoChonk v2 gather during a restore".into());
        }
        let current = self.scoped_page_id(logical_page)?;
        if current != expected_id {
            return Err(format!(
                "NemoChonk v2 page {logical_page} is {current:?}, not {expected_id:?}"
            ));
        }
        let stored = self.compat.stored_page_bytes as usize;
        expect_eq("page buffer bytes", dst_aligned.len(), stored)?;
        let raw = self.compat.raw_page_bytes as usize;
        self.gather_page_bytes(logical_page, &mut dst_aligned[..raw])?;
        dst_aligned[raw..].fill(0);
        Ok(())
    }

    fn mutable_state_bytes(&self) -> usize {
        nemochonk_mutable_state_bytes(self.device.layout(), self.pos()).unwrap_or(0)
    }

    fn gather_mutable_state(&self, dst: &mut [u8]) -> Result<(), String> {
        if self.pending.is_some() {
            return Err("NemoChonk v2 gather during a restore".into());
        }
        if self.committed_tokens.is_empty() {
            return Err("NemoChonk v2 lane has no committed state".into());
        }
        self.pack_mutable(dst)
    }

    fn export_sampler(&self) -> Option<SamplerWire> {
        self.sampler.clone()
    }

    fn begin_restore(
        &mut self,
        committed_tokens: &[u32],
        full_page_count: usize,
        tail_kv_tokens: u16,
        sampler: Option<&SamplerWire>,
    ) -> Result<Vec<ScopedPageId>, String> {
        if self.pending.is_some() {
            return Err("NemoChonk v2 restore is already in progress".into());
        }
        let rows = committed_tokens.len();
        check_restore_shape(
            rows,
            full_page_count,
            tail_kv_tokens,
            self.device.layout().max_seq_len,
        )?;
        // Map every restored row before any page or tail scatter.
        self.device.commit_through(rows)?;
        if self.device.mapped_tokens() < rows {
            return Err("NemoChonk v2 commit_through did not map the restored prefix".into());
        }
        self.meta.reset_all();
        self.committed_tokens.clear();
        self.sampler = None;
        self.pending = Some(PendingRestore {
            tokens: committed_tokens.to_vec(),
            sampler: sampler.cloned(),
            pages_received: vec![false; full_page_count],
            state_received: false,
        });
        (0..full_page_count)
            .map(|page| self.scoped_page_id(page))
            .collect()
    }

    fn scatter_full_page(
        &mut self,
        logical_page: usize,
        target_id: ScopedPageId,
        src_aligned: &[u8],
    ) -> Result<(), String> {
        if self.pending.is_none() {
            return Err("NemoChonk v2 scatter without a restore in progress".into());
        }
        let current = self.scoped_page_id(logical_page)?;
        if current != target_id {
            return Err(format!(
                "NemoChonk v2 page {logical_page} is {current:?}, not {target_id:?}"
            ));
        }
        let stored = self.compat.stored_page_bytes as usize;
        expect_eq("page buffer bytes", src_aligned.len(), stored)?;
        if src_aligned[self.compat.raw_page_bytes as usize..]
            .iter()
            .any(|&b| b != 0)
        {
            return Err("NemoChonk v2 page padding is not zero".into());
        }
        self.scatter_page_bytes(logical_page, &src_aligned[..self.compat.raw_page_bytes as usize])?;
        if let Some(pending) = &mut self.pending {
            pending.pages_received[logical_page] = true;
        }
        Ok(())
    }

    fn scatter_mutable_state(&mut self, src: &[u8]) -> Result<(), String> {
        if self.pending.is_none() {
            return Err("NemoChonk v2 scatter without a restore in progress".into());
        }
        self.unpack_mutable(src)?;
        if let Some(pending) = &mut self.pending {
            pending.state_received = true;
        }
        Ok(())
    }

    fn finish_restore(&mut self) -> Result<(), String> {
        let pending = self
            .pending
            .as_ref()
            .ok_or("NemoChonk v2 finish without a restore in progress")?;
        if let Some(page) = pending.pages_received.iter().position(|&got| !got) {
            return Err(format!("NemoChonk v2 restore is missing page {page}"));
        }
        if !pending.state_received {
            return Err("NemoChonk v2 restore is missing the mutable state".into());
        }
        if let Some(pending) = self.pending.take() {
            self.committed_tokens = pending.tokens;
            self.sampler = pending.sampler;
        }
        Ok(())
    }

    fn abort_and_invalidate(&mut self) {
        self.meta.reset_all();
        self.committed_tokens.clear();
        self.sampler = None;
        self.pending = None;
    }
}

/// Host-only stand-in for GPU slabs, used by CPU checkpoint tests.
#[cfg(test)]
pub struct CpuNemoChonkDevice {
    layout: NemoChonkKvLayout,
    fingerprint: [u8; 32],
    planes: Vec<Vec<u8>>,
    gdp: NemoChonkGdpSnapshot,
    mapped_tokens: usize,
    shrink: bool,
    pub log: Vec<CpuDeviceEvent>,
}

#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CpuDeviceEvent {
    Commit(usize),
    Write { plane: usize, start: usize, tokens: usize },
}

#[cfg(test)]
impl CpuNemoChonkDevice {
    pub fn new(layout: NemoChonkKvLayout, fingerprint: [u8; 32], shrink: bool) -> Self {
        let planes = layout
            .plane_row_bytes()
            .into_iter()
            .map(|row| vec![0u8; layout.max_seq_len * row])
            .collect();
        let mapped_tokens = if shrink { 0 } else { layout.max_seq_len };
        Self {
            gdp: NemoChonkGdpSnapshot::zeroed(&layout),
            layout,
            fingerprint,
            planes,
            mapped_tokens,
            shrink,
            log: Vec::new(),
        }
    }

    pub fn fill_prefix(&mut self, tokens: usize, seed: u8) {
        for (p, plane) in self.planes.iter_mut().enumerate() {
            let row = self.layout.plane_row_bytes()[p];
            for t in 0..tokens {
                for i in 0..row {
                    plane[t * row + i] = seed
                        .wrapping_add(p as u8)
                        .wrapping_add(t as u8)
                        .wrapping_add(i as u8);
                }
            }
        }
        for (i, conv) in self.gdp.conv.iter_mut().enumerate() {
            for (j, b) in conv.iter_mut().enumerate() {
                *b = seed.wrapping_add(i as u8).wrapping_add(j as u8) | 1;
            }
        }
        for (i, ssm) in self.gdp.ssm.iter_mut().enumerate() {
            for (j, b) in ssm.iter_mut().enumerate() {
                *b = seed.wrapping_add(0x40).wrapping_add(i as u8).wrapping_add(j as u8) | 1;
            }
        }
        if !self.shrink {
            self.mapped_tokens = self.layout.max_seq_len;
        } else {
            self.mapped_tokens = tokens;
        }
    }

    pub fn plane_bytes(&self, plane: usize, tokens: usize) -> Vec<u8> {
        let row = self.layout.plane_row_bytes()[plane];
        self.planes[plane][..tokens * row].to_vec()
    }
}

#[cfg(test)]
impl NemoChonkStateDevice for CpuNemoChonkDevice {
    fn layout(&self) -> &NemoChonkKvLayout {
        &self.layout
    }

    fn fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }

    fn commit_through(&mut self, token_count: usize) -> Result<(), String> {
        if token_count > self.layout.max_seq_len {
            return Err("CPU fake commit exceeds max_seq_len".into());
        }
        self.log.push(CpuDeviceEvent::Commit(token_count));
        if token_count > self.mapped_tokens {
            self.mapped_tokens = token_count;
        }
        Ok(())
    }

    fn mapped_tokens(&self) -> usize {
        self.mapped_tokens
    }

    fn read_plane(
        &self,
        plane: usize,
        start_token: usize,
        tokens: usize,
        dst: &mut [u8],
    ) -> Result<(), String> {
        let row = plane_row(&self.layout, plane)?;
        expect_eq("CPU plane read bytes", dst.len(), tokens * row)?;
        if tokens == 0 {
            return Ok(());
        }
        ensure_mapped(self.mapped_tokens, start_token, tokens)?;
        let start = start_token * row;
        dst.copy_from_slice(&self.planes[plane][start..start + dst.len()]);
        Ok(())
    }

    fn write_plane(
        &mut self,
        plane: usize,
        start_token: usize,
        tokens: usize,
        src: &[u8],
    ) -> Result<(), String> {
        let row = plane_row(&self.layout, plane)?;
        expect_eq("CPU plane write bytes", src.len(), tokens * row)?;
        if tokens == 0 {
            return Ok(());
        }
        ensure_mapped(self.mapped_tokens, start_token, tokens)?;
        self.log.push(CpuDeviceEvent::Write {
            plane,
            start: start_token,
            tokens,
        });
        let start = start_token * row;
        self.planes[plane][start..start + src.len()].copy_from_slice(src);
        Ok(())
    }

    fn snapshot_gdp(&self) -> Result<NemoChonkGdpSnapshot, String> {
        Ok(self.gdp.clone())
    }

    fn restore_gdp(&mut self, snap: &NemoChonkGdpSnapshot) -> Result<(), String> {
        snap.check(&self.layout)?;
        self.gdp = snap.clone();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk_cache::checkpoint_fingerprint;
    use crate::nemochonk_kv::{nano_nemochonk_json, tiny_nemochonk_json};
    use crate::prefix_cache::ssd_cache::format::{GuaranteeTier, RngAlgo};
    use crate::prefix_cache::ssd_cache::v2_store::{V2Selector, V2Store, V2StoreConfig};
    use std::sync::atomic::{AtomicU64, Ordering};

    fn tiny_cfg() -> NemoChonkConfig {
        NemoChonkConfig::from_json(tiny_nemochonk_json()).unwrap()
    }

    fn nano_cfg() -> NemoChonkConfig {
        NemoChonkConfig::from_json(nano_nemochonk_json()).unwrap()
    }

    fn tiny_layout(mtp: bool) -> NemoChonkKvLayout {
        NemoChonkKvLayout::from_config(&tiny_cfg(), 256, mtp).unwrap()
    }

    fn adapter(
        tokens: Vec<u32>,
        seed: u8,
        fp8_trunk: bool,
        mtp: bool,
        shrink: bool,
    ) -> NemoChonkHybridAdapter<CpuNemoChonkDevice> {
        let cfg = tiny_cfg();
        let layout = tiny_layout(mtp);
        let fp = checkpoint_fingerprint(&cfg, fp8_trunk, false, false, mtp);
        let mut device = CpuNemoChonkDevice::new(layout.clone(), fp, shrink);
        if !tokens.is_empty() {
            device.fill_prefix(tokens.len(), seed);
        }
        let meta = PageMetaTable::new(layout.max_seq_len.div_ceil(NEMOCHONK_PAGE_TOKENS));
        let mut adapter = NemoChonkHybridAdapter::new(
            device,
            &cfg,
            &NemoChonkCompatIdentity::cpu_exact(fp8_trunk),
            tokens,
            meta,
        )
        .unwrap();
        adapter.set_sampler(Some(sampler()));
        adapter
    }

    fn sampler() -> SamplerWire {
        SamplerWire {
            rng_algo: RngAlgo::SplitMix64,
            rng_state: 0x1234_5678_9abc_def0,
            initial_seed: Some(77),
            temperature_bits: 0.8f32.to_bits(),
            top_p_bits: 0.95f32.to_bits(),
            top_k: 32,
            presence_penalty_bits: 0.1f32.to_bits(),
            repetition_penalty_bits: 1.05f32.to_bits(),
            prompt_len: 100,
            history_enabled: true,
            prompt_only_tokens: vec![1, 5, 9],
            generated_tokens: vec![2, 6],
        }
    }

    struct TempDir(std::path::PathBuf);
    impl TempDir {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "bare-nemochonk-v2-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn page_size_math_matches_nano_and_tiny_layouts() {
        let nano = NemoChonkKvLayout::from_config(&nano_cfg(), 4096, false).unwrap();
        assert_eq!(nano.raw_page_bytes().unwrap(), 337_920);
        assert_eq!(nemochonk_raw_page_bytes(&nano).unwrap(), 337_920);
        let stored = nemochonk_staging_bytes(&nano).unwrap();
        assert!(stored >= 337_920);
        assert!(stored.is_multiple_of(PAGE_ALIGN));
        let tiny = tiny_layout(true);
        assert_eq!(
            tiny.raw_page_bytes().unwrap(),
            64 * tiny.bytes_per_token_target
        );
        let spec = nemochonk_compat_spec(
            &tiny_cfg(),
            &tiny,
            &NemoChonkCompatIdentity::cpu_exact(false),
        )
        .unwrap();
        assert_eq!(spec.page_tokens, 64);
        assert_eq!(spec.raw_page_bytes as usize, tiny.raw_page_bytes().unwrap());
        assert_eq!(spec.kv_format, KvFormat::Fp8E4m3);
        let other = nemochonk_compat_spec(
            &tiny_cfg(),
            &tiny,
            &NemoChonkCompatIdentity::cpu_exact(true),
        )
        .unwrap();
        assert_ne!(spec, other);
        assert_ne!(spec.layout_sha256, other.layout_sha256);
    }

    #[test]
    fn fp8_modes_never_share_checkpoints() {
        let specs: Vec<_> = [(false, false), (true, false), (false, true), (true, true)]
            .map(|(fp8_trunk, fp8_gdp)| {
                let identity = NemoChonkCompatIdentity {
                    fp8_gdp,
                    ..NemoChonkCompatIdentity::cpu_exact(fp8_trunk)
                };
                nemochonk_compat_spec(&tiny_cfg(), &tiny_layout(true), &identity).unwrap()
            })
            .into();
        assert_eq!(specs[0].quant_flags & quant_flags::FP8_DENSE, 0);
        for (i, a) in specs.iter().enumerate() {
            assert_eq!(a.exec_mode, ExecModeWire::Exact);
            for b in &specs[..i] {
                assert_ne!(a.model_fingerprint, b.model_fingerprint);
                assert_ne!(a.layout_sha256, b.layout_sha256);
            }
        }
    }

    #[test]
    fn exact_and_fast_never_share_checkpoints() {
        let spec = |exec_mode| {
            let identity = NemoChonkCompatIdentity {
                exec_mode,
                ..NemoChonkCompatIdentity::cpu_exact(false)
            };
            nemochonk_compat_spec(&tiny_cfg(), &tiny_layout(true), &identity).unwrap()
        };
        let (exact, fast) = (spec(ExecModeWire::Exact), spec(ExecModeWire::Fast));
        assert_eq!(exact.exec_mode, ExecModeWire::Exact);
        assert_eq!(fast.exec_mode, ExecModeWire::Fast);
        assert_ne!(exact.model_fingerprint, fast.model_fingerprint);
        assert_ne!(exact.layout_sha256, fast.layout_sha256);
        // The engine's fingerprint and that of its checkpoints agree in both modes.
        for (spec, fast) in [(exact, false), (fast, true)] {
            let fp = checkpoint_fingerprint(&tiny_cfg(), false, false, fast, true);
            assert_eq!(spec.model_fingerprint, fp[..16]);
        }
    }

    #[test]
    fn restore_shape_and_mutable_header_roundtrip() {
        assert!(check_restore_shape(128, 2, 0, 1000).is_ok());
        assert!(check_restore_shape(145, 2, 17, 1000).is_ok());
        assert!(check_restore_shape(17, 0, 17, 1000).is_ok());
        assert!(check_restore_shape(144, 2, 17, 1000).is_err());
        assert!(check_restore_shape(0, 0, 0, 1000).is_err());
        let layout = tiny_layout(true);
        for pos in [64usize, 81, 128] {
            let bytes = nemochonk_mutable_state_bytes(&layout, pos).unwrap();
            assert!(bytes > MUTABLE_STATE_HEADER_BYTES);
            assert!(bytes > layout.gdp_state_bytes);
        }
        let aligned = nemochonk_mutable_state_bytes(&layout, 64).unwrap();
        let tail = nemochonk_mutable_state_bytes(&layout, 65).unwrap();
        assert!(tail > aligned);
    }

    #[test]
    fn commit_through_runs_before_scatter_under_shrink() {
        let tokens: Vec<u32> = (1..=81).collect();
        let source = adapter(tokens.clone(), 0x11, false, true, true);
        let mut page = vec![0u8; source.compat_spec().stored_page_bytes as usize];
        source
            .gather_full_page(0, source.scoped_page_id(0).unwrap(), &mut page)
            .unwrap();
        let mut state = vec![0u8; source.mutable_state_bytes()];
        source.gather_mutable_state(&mut state).unwrap();

        let mut target = adapter(Vec::new(), 0, false, true, true);
        assert_eq!(target.device().mapped_tokens(), 0);
        let ids = target
            .begin_restore(&tokens, 1, 17, Some(&sampler()))
            .unwrap();
        assert_eq!(
            target.device().log.first(),
            Some(&CpuDeviceEvent::Commit(81))
        );
        assert!(target.device().mapped_tokens() >= 81);
        target.scatter_full_page(0, ids[0], &page).unwrap();
        assert!(matches!(
            target.device().log.get(1),
            Some(CpuDeviceEvent::Write { .. })
        ));
        target.scatter_mutable_state(&state).unwrap();
        target.finish_restore().unwrap();
        assert_eq!(target.committed_tokens(), tokens.as_slice());
        assert_eq!(
            target.device().plane_bytes(0, 81),
            source.device().plane_bytes(0, 81)
        );
        assert_eq!(
            target.device().snapshot_gdp().unwrap(),
            source.device().snapshot_gdp().unwrap()
        );
    }

    #[test]
    fn incremental_save_restore_reuse_tamper_and_incompatibility() {
        let dir = TempDir::new();
        let mut store = V2Store::open_with_config(V2StoreConfig {
            dir: dir.0.clone(),
            ..Default::default()
        })
        .unwrap();
        let turn1_tokens: Vec<u32> = (1..=81).collect();
        let mut turn1 = adapter(turn1_tokens.clone(), 0x21, false, true, true);
        let saved1 = store
            .save_pinned(
                &mut turn1,
                None,
                Some("turn1"),
                GuaranteeTier::BitwiseContinuation,
            )
            .unwrap();
        assert_eq!((saved1.reused_pages, saved1.written_pages), (0, 1));

        let turn2_tokens: Vec<u32> = (1..=145).collect();
        turn1.device_mut().fill_prefix(145, 0x21);
        turn1.set_committed_tokens(turn2_tokens.clone());
        turn1.invalidate_from_pos(81);
        let saved2 = store
            .save_pinned(
                &mut turn1,
                Some(saved1.ckpt_id),
                Some("turn2"),
                GuaranteeTier::BitwiseContinuation,
            )
            .unwrap();
        assert_eq!((saved2.reused_pages, saved2.written_pages), (1, 1));

        let mut restored = adapter(Vec::new(), 0, false, true, true);
        let report = store
            .restore_by_selector(
                V2Selector::Tag("turn2"),
                &mut restored,
                GuaranteeTier::BitwiseContinuation,
                false,
            )
            .unwrap();
        assert_eq!(report.restored_tokens, 145);
        assert_eq!(report.tail_kv_tokens, 17);
        assert_eq!(restored.committed_tokens(), turn2_tokens.as_slice());
        assert_eq!(
            restored.device().plane_bytes(0, 145),
            turn1.device().plane_bytes(0, 145)
        );
        assert_eq!(restored.export_sampler().as_ref(), Some(&sampler()));

        // Branch back to turn 1.
        let mut branched = adapter(Vec::new(), 0, false, true, true);
        store
            .restore_by_selector(
                V2Selector::Tag("turn1"),
                &mut branched,
                GuaranteeTier::BitwiseContinuation,
                false,
            )
            .unwrap();
        assert_eq!(branched.committed_tokens(), turn1_tokens.as_slice());

        // Incompatible fingerprint / fp8_trunk is rejected.
        let mut foreign = adapter(Vec::new(), 0, true, true, true);
        let err = store
            .restore_by_selector(
                V2Selector::Tag("turn2"),
                &mut foreign,
                GuaranteeTier::BitwiseContinuation,
                false,
            )
            .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("incompatible") || msg.contains("mismatch") || msg.contains("KV restore"),
            "{msg}"
        );

        drop(store);
        // Tamper a segment payload and expect integrity failure.
        let seg_dir = dir.0.join("seg");
        let mut segs: Vec<_> = std::fs::read_dir(&seg_dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .collect();
        segs.sort();
        let path = segs.first().expect("segment file");
        let mut bytes = std::fs::read(path).unwrap();
        let at = bytes.len() / 2;
        bytes[at] ^= 0xff;
        std::fs::write(path, bytes).unwrap();
        let store = V2Store::open_with_config(V2StoreConfig {
            dir: dir.0.clone(),
            ..Default::default()
        })
        .unwrap();
        let mut victim = adapter(Vec::new(), 0, false, true, true);
        assert!(store
            .restore_by_selector(
                V2Selector::Tag("turn2"),
                &mut victim,
                GuaranteeTier::KvRestore,
                false,
            )
            .is_err());
    }

    #[test]
    fn mutable_state_rejects_truncated_and_flipped_headers() {
        let tokens: Vec<u32> = (1..=70).collect();
        let source = adapter(tokens, 0x33, false, false, false);
        let mut bytes = vec![0u8; source.mutable_state_bytes()];
        source.gather_mutable_state(&mut bytes).unwrap();
        let mut target = adapter(Vec::new(), 0, false, false, false);
        target
            .begin_restore(source.committed_tokens(), 1, 6, None)
            .unwrap();
        for at in [0usize, 4, 8, 16, 24, 56] {
            let mut bad = bytes.clone();
            bad[at] ^= 0x40;
            assert!(target.scatter_mutable_state(&bad).is_err(), "byte {at}");
        }
        assert!(target.scatter_mutable_state(&bytes[..bytes.len() - 1]).is_err());
        target.scatter_mutable_state(&bytes).unwrap();
    }
}
