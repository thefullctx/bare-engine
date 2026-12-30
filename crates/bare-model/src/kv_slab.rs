//! CUDA VMM KV slab geometry and demand-paging planner.
//!
//! Each K plane, V plane, and Qwen4 indexer `block_keys` plane is an independent
//! reserved virtual slab. Planes are never packed sequentially into one monotonic
//! reservation: writing a late layer at token 1 would otherwise force committing
//! almost the entire context up front.
//!
//! This module is pure, deterministic, CPU-testable planning logic. It does not
//! map memory or talk to the CUDA driver.

use bare_runtime::vmm_budget::VmmBudgetTracker;

/// Default CUDA VMM allocation granule on GB10 (2 MiB).
pub const DEFAULT_VMM_GRANULE_BYTES: usize = 2 * 1024 * 1024;

/// Denied VMM commits recorded by `budget`, or `0` when the engine has no tracker.
pub fn vmm_denied_count(budget: Option<&VmmBudgetTracker>) -> u64 {
    budget.map(|tracker| tracker.snapshot().denied_count).unwrap_or(0)
}

/// `.bssd` v2 page length in tokens, shared by the contiguous cache families.
pub const BSSD_V2_PAGE_TOKENS: usize = 64;

/// Align `bytes` up to a power-of-two `granularity`.
///
/// `align_up_granule(0, g)` is `Ok(0)` for any valid `g`. Overflow while rounding
/// up returns `Err`.
pub fn align_up_granule(bytes: usize, granularity: usize) -> Result<usize, String> {
    if granularity == 0 || !granularity.is_power_of_two() {
        return Err(format!(
            "VMM granularity {granularity} must be a nonzero power of two"
        ));
    }
    if bytes == 0 {
        return Ok(0);
    }
    let mask = granularity - 1;
    let rounded = bytes
        .checked_add(mask)
        .ok_or_else(|| format!("VMM granule alignment overflow for {bytes} bytes"))?;
    Ok(rounded & !mask)
}

/// Which logical KV plane a slab stores.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvPlaneKind {
    Key,
    Value,
    IndexerBlockKeys,
}

/// Element format of a KV plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvStorageFormat {
    Bf16,
    Fp8E4m3,
    Nvfp4,
}

/// How a plane's rows are addressed as the sequence or page pool grows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaneIndexing {
    PerToken,
    BlockRatio { tokens_per_block: usize },
    PerPhysicalPage { page_tokens: usize },
}

/// Geometry of one independently reserved virtual KV slab.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlabPlaneSpec {
    pub layer_index: usize,
    pub kind: KvPlaneKind,
    pub row_bytes: usize,
    pub max_rows: usize,
    pub reserved_bytes: usize,
    pub indexing: PlaneIndexing,
}

/// Eager contiguous allocation versus VMM reservation and commit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KvSlabSavings {
    pub eager_bytes: usize,
    pub reserved_virtual_bytes: usize,
    pub vmm_committed_bytes: usize,
    pub saved_bytes: usize,
    pub saved_ratio: f64,
}

/// Full set of independent KV slabs for one model family.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvSlabLayout {
    pub model_family: &'static str,
    pub format: KvStorageFormat,
    pub granularity_bytes: usize,
    pub page_tokens: usize,
    pub max_tokens: usize,
    pub planes: Vec<SlabPlaneSpec>,
}

impl KvSlabLayout {
    /// Muse Glimmer global NoPE K/V slabs. Local SWA rings are out of scope.
    pub fn muse_glimmer_global(
        num_global_layers: usize,
        kv_heads: usize,
        head_dim: usize,
        format: KvStorageFormat,
        max_seq_len: usize,
        granularity_bytes: usize,
    ) -> Result<Self, String> {
        require_nonzero("num_global_layers", num_global_layers)?;
        require_nonzero("kv_heads", kv_heads)?;
        require_nonzero("head_dim", head_dim)?;
        require_nonzero("max_seq_len", max_seq_len)?;
        validate_granularity(granularity_bytes)?;
        let row_bytes = muse_global_row_bytes(kv_heads, head_dim, format)?;
        let mut planes = Vec::with_capacity(num_global_layers.saturating_mul(2));
        for layer_index in 0..num_global_layers {
            planes.push(make_plane(
                layer_index,
                KvPlaneKind::Key,
                row_bytes,
                max_seq_len,
                PlaneIndexing::PerToken,
                granularity_bytes,
            )?);
            planes.push(make_plane(
                layer_index,
                KvPlaneKind::Value,
                row_bytes,
                max_seq_len,
                PlaneIndexing::PerToken,
                granularity_bytes,
            )?);
        }
        finish_layout(
            "muse_glimmer_global",
            format,
            granularity_bytes,
            BSSD_V2_PAGE_TOKENS,
            max_seq_len,
            planes,
        )
    }

    /// Qwen4 single-lane contiguous K/V plus indexer `block_keys` slabs.
    pub fn qwen4_single_lane(
        num_qsa_layers: usize,
        kv_heads: usize,
        head_dim: usize,
        indexer_head_dim: usize,
        block_ratio: usize,
        max_seq_len: usize,
        granularity_bytes: usize,
    ) -> Result<Self, String> {
        require_nonzero("num_qsa_layers", num_qsa_layers)?;
        require_nonzero("kv_heads", kv_heads)?;
        require_nonzero("head_dim", head_dim)?;
        require_nonzero("indexer_head_dim", indexer_head_dim)?;
        require_nonzero("block_ratio", block_ratio)?;
        require_nonzero("max_seq_len", max_seq_len)?;
        validate_granularity(granularity_bytes)?;
        let kv_row_bytes = bf16_row_bytes(kv_heads, head_dim)?;
        let indexer_row_bytes = checked_mul(indexer_head_dim, 2, "indexer block-key row bytes")?;
        let indexer_max_rows = max_seq_len.div_ceil(block_ratio);
        let mut planes = Vec::with_capacity(num_qsa_layers.saturating_mul(3));
        for layer_index in 0..num_qsa_layers {
            planes.push(make_plane(
                layer_index,
                KvPlaneKind::Key,
                kv_row_bytes,
                max_seq_len,
                PlaneIndexing::PerToken,
                granularity_bytes,
            )?);
            planes.push(make_plane(
                layer_index,
                KvPlaneKind::Value,
                kv_row_bytes,
                max_seq_len,
                PlaneIndexing::PerToken,
                granularity_bytes,
            )?);
            planes.push(make_plane(
                layer_index,
                KvPlaneKind::IndexerBlockKeys,
                indexer_row_bytes,
                indexer_max_rows,
                PlaneIndexing::BlockRatio {
                    tokens_per_block: block_ratio,
                },
                granularity_bytes,
            )?);
        }
        finish_layout(
            "qwen4_single_lane",
            KvStorageFormat::Bf16,
            granularity_bytes,
            BSSD_V2_PAGE_TOKENS,
            max_seq_len,
            planes,
        )
    }

    /// Qwen4 paged pool: one K slab and one V slab per QSA layer, indexed by
    /// ascending physical page.
    pub fn qwen4_paged_pool(
        num_qsa_layers: usize,
        kv_heads: usize,
        head_dim: usize,
        page_size: usize,
        max_physical_pages: usize,
        granularity_bytes: usize,
    ) -> Result<Self, String> {
        require_nonzero("num_qsa_layers", num_qsa_layers)?;
        require_nonzero("kv_heads", kv_heads)?;
        require_nonzero("head_dim", head_dim)?;
        require_nonzero("page_size", page_size)?;
        require_nonzero("max_physical_pages", max_physical_pages)?;
        validate_granularity(granularity_bytes)?;
        let token_row_bytes = bf16_row_bytes(kv_heads, head_dim)?;
        let page_row_bytes = checked_mul(page_size, token_row_bytes, "Qwen4 page row bytes")?;
        let max_tokens = checked_mul(
            max_physical_pages,
            page_size,
            "Qwen4 paged pool max_tokens",
        )?;
        let indexing = PlaneIndexing::PerPhysicalPage {
            page_tokens: page_size,
        };
        let mut planes = Vec::with_capacity(num_qsa_layers.saturating_mul(2));
        for layer_index in 0..num_qsa_layers {
            planes.push(make_plane(
                layer_index,
                KvPlaneKind::Key,
                page_row_bytes,
                max_physical_pages,
                indexing,
                granularity_bytes,
            )?);
            planes.push(make_plane(
                layer_index,
                KvPlaneKind::Value,
                page_row_bytes,
                max_physical_pages,
                indexing,
                granularity_bytes,
            )?);
        }
        finish_layout(
            "qwen4_paged_pool",
            KvStorageFormat::Bf16,
            granularity_bytes,
            page_size,
            max_tokens,
            planes,
        )
    }

    /// Qwen3.5/3.8 full-attention K/V slabs in calibrated FP8 E4M3.
    pub fn qwen35_full_attention(
        num_full_layers: usize,
        kv_heads: usize,
        head_dim: usize,
        max_seq_len: usize,
        granularity_bytes: usize,
    ) -> Result<Self, String> {
        require_nonzero("num_full_layers", num_full_layers)?;
        require_nonzero("kv_heads", kv_heads)?;
        require_nonzero("head_dim", head_dim)?;
        require_nonzero("max_seq_len", max_seq_len)?;
        validate_granularity(granularity_bytes)?;
        let row_bytes = checked_mul(kv_heads, head_dim, "Qwen3.5 FP8 KV row bytes")?;
        kv_pair_layout(
            "qwen35_full_attention",
            KvStorageFormat::Fp8E4m3,
            num_full_layers,
            row_bytes,
            max_seq_len,
            granularity_bytes,
        )
    }

    /// Qwen3-MoE BF16 K/V slabs.
    pub fn qwen3_moe(
        num_layers: usize,
        kv_heads: usize,
        head_dim: usize,
        max_seq_len: usize,
        granularity_bytes: usize,
    ) -> Result<Self, String> {
        require_nonzero("num_layers", num_layers)?;
        require_nonzero("kv_heads", kv_heads)?;
        require_nonzero("head_dim", head_dim)?;
        require_nonzero("max_seq_len", max_seq_len)?;
        validate_granularity(granularity_bytes)?;
        let row_bytes = bf16_row_bytes(kv_heads, head_dim)?;
        kv_pair_layout(
            "qwen3_moe",
            KvStorageFormat::Bf16,
            num_layers,
            row_bytes,
            max_seq_len,
            granularity_bytes,
        )
    }

    /// Inkling-2 BF16 K/V slabs.
    pub fn inkling2(
        num_layers: usize,
        kv_heads: usize,
        head_dim: usize,
        max_seq_len: usize,
        granularity_bytes: usize,
    ) -> Result<Self, String> {
        require_nonzero("num_layers", num_layers)?;
        require_nonzero("kv_heads", kv_heads)?;
        require_nonzero("head_dim", head_dim)?;
        require_nonzero("max_seq_len", max_seq_len)?;
        validate_granularity(granularity_bytes)?;
        let row_bytes = bf16_row_bytes(kv_heads, head_dim)?;
        kv_pair_layout(
            "inkling2",
            KvStorageFormat::Bf16,
            num_layers,
            row_bytes,
            max_seq_len,
            granularity_bytes,
        )
    }

    /// Sum of per-plane virtual reservations.
    pub fn total_reserved_bytes(&self) -> usize {
        self.planes
            .iter()
            .fold(0usize, |acc, plane| acc.saturating_add(plane.reserved_bytes))
    }

    /// Sum of unaligned `row_bytes * max_rows` across planes.
    pub fn eager_unaligned_bytes(&self) -> usize {
        self.planes.iter().fold(0usize, |acc, plane| {
            acc.saturating_add(plane.row_bytes.saturating_mul(plane.max_rows))
        })
    }

    /// Granule-aligned bytes needed on each plane to hold `tokens` tokens.
    pub fn needed_bytes_per_plane_for_tokens(&self, tokens: usize) -> Result<Vec<usize>, String> {
        if tokens > self.max_tokens {
            return Err(format!(
                "needed tokens {tokens} exceed layout max_tokens {}",
                self.max_tokens
            ));
        }
        let mut needed = Vec::with_capacity(self.planes.len());
        for plane in &self.planes {
            let rows = rows_for_tokens(plane.indexing, tokens)?;
            needed.push(aligned_plane_bytes(
                rows,
                plane.row_bytes,
                plane.reserved_bytes,
                self.granularity_bytes,
            )?);
        }
        Ok(needed)
    }

    /// Granule-aligned bytes needed on each plane to hold `physical_pages` pages.
    pub fn needed_bytes_per_plane_for_pages(
        &self,
        physical_pages: usize,
    ) -> Result<Vec<usize>, String> {
        if self.planes.is_empty()
            || self
                .planes
                .iter()
                .any(|plane| !matches!(plane.indexing, PlaneIndexing::PerPhysicalPage { .. }))
        {
            return Err(
                "needed_bytes_per_plane_for_pages requires every plane to use PerPhysicalPage indexing"
                    .into(),
            );
        }
        let mut needed = Vec::with_capacity(self.planes.len());
        for plane in &self.planes {
            if physical_pages > plane.max_rows {
                return Err(format!(
                    "physical pages {physical_pages} exceed plane max_rows {}",
                    plane.max_rows
                ));
            }
            needed.push(aligned_plane_bytes(
                physical_pages,
                plane.row_bytes,
                plane.reserved_bytes,
                self.granularity_bytes,
            )?);
        }
        Ok(needed)
    }

    /// Total committed bytes required to hold `tokens` tokens.
    pub fn committed_bytes_for_tokens(&self, tokens: usize) -> Result<usize, String> {
        sum_bytes(&self.needed_bytes_per_plane_for_tokens(tokens)?)
    }

    /// Bytes required to restore `full_pages` complete `.bssd` v2 pages plus a tail.
    pub fn committed_bytes_for_bssd_restore(
        &self,
        full_pages: usize,
        tail_tokens: usize,
    ) -> Result<usize, String> {
        let total = full_pages
            .checked_mul(self.page_tokens)
            .and_then(|n| n.checked_add(tail_tokens))
            .ok_or_else(|| {
                format!(
                    "bssd restore token count overflow: {full_pages} pages * {} + {tail_tokens}",
                    self.page_tokens
                )
            })?;
        self.committed_bytes_for_tokens(total)
    }

    /// Eager contiguous bytes versus VMM commit at `active_tokens`.
    pub fn savings_summary(&self, active_tokens: usize) -> Result<KvSlabSavings, String> {
        let eager_bytes = self.eager_unaligned_bytes();
        let reserved_virtual_bytes = self.total_reserved_bytes();
        let vmm_committed_bytes = self.committed_bytes_for_tokens(active_tokens)?;
        let saved_bytes = eager_bytes.saturating_sub(vmm_committed_bytes);
        let saved_ratio = if eager_bytes == 0 {
            0.0
        } else {
            saved_bytes as f64 / eager_bytes as f64
        };
        Ok(KvSlabSavings {
            eager_bytes,
            reserved_virtual_bytes,
            vmm_committed_bytes,
            saved_bytes,
            saved_ratio,
        })
    }
}

/// Driver-facing commit/shrink hook. Planning code never maps memory itself.
pub trait SlabCommitSink {
    fn commit_planes(&mut self, needed_bytes_per_plane: &[usize]) -> Result<usize, String>;
    fn shrink_planes(&mut self, keep_bytes_per_plane: &[usize]) -> Result<usize, String>;
}

/// Monotonic demand-paging watermark over a [`KvSlabLayout`].
pub struct KvCommitWatermark {
    layout: KvSlabLayout,
    committed_tokens: usize,
    committed_pages: usize,
}

impl KvCommitWatermark {
    pub fn new(layout: KvSlabLayout) -> Self {
        Self {
            layout,
            committed_tokens: 0,
            committed_pages: 0,
        }
    }

    pub fn layout(&self) -> &KvSlabLayout {
        &self.layout
    }

    pub fn committed_tokens(&self) -> usize {
        self.committed_tokens
    }

    pub fn committed_pages(&self) -> usize {
        self.committed_pages
    }

    /// Grow token-addressed planes to `needed_tokens`. Failure leaves the watermark unchanged.
    pub fn ensure_tokens(
        &mut self,
        needed_tokens: usize,
        sink: &mut dyn SlabCommitSink,
    ) -> Result<usize, String> {
        if needed_tokens <= self.committed_tokens {
            return Ok(0);
        }
        let needed = self
            .layout
            .needed_bytes_per_plane_for_tokens(needed_tokens)?;
        let delta = sink.commit_planes(&needed)?;
        self.committed_tokens = needed_tokens;
        Ok(delta)
    }

    /// Commit the granules required to restore `.bssd` v2 pages plus a tail.
    pub fn ensure_bssd_restore(
        &mut self,
        full_pages: usize,
        tail_tokens: usize,
        sink: &mut dyn SlabCommitSink,
    ) -> Result<usize, String> {
        let total = full_pages
            .checked_mul(self.layout.page_tokens)
            .and_then(|n| n.checked_add(tail_tokens))
            .ok_or_else(|| {
                format!(
                    "bssd restore token count overflow: {full_pages} pages * {} + {tail_tokens}",
                    self.layout.page_tokens
                )
            })?;
        self.ensure_tokens(total, sink)
    }

    /// Grow paged planes to `needed_pages`. Failure leaves the watermark unchanged.
    pub fn ensure_physical_pages(
        &mut self,
        needed_pages: usize,
        sink: &mut dyn SlabCommitSink,
    ) -> Result<usize, String> {
        if needed_pages <= self.committed_pages {
            return Ok(0);
        }
        let needed = self
            .layout
            .needed_bytes_per_plane_for_pages(needed_pages)?;
        let delta = sink.commit_planes(&needed)?;
        self.committed_pages = needed_pages;
        Ok(delta)
    }

    /// Shrink token-addressed planes to `keep_tokens`. Failure leaves the watermark unchanged.
    pub fn shrink_tokens(
        &mut self,
        keep_tokens: usize,
        sink: &mut dyn SlabCommitSink,
    ) -> Result<usize, String> {
        if keep_tokens > self.layout.max_tokens {
            return Err(format!(
                "keep tokens {keep_tokens} exceed layout max_tokens {}",
                self.layout.max_tokens
            ));
        }
        if keep_tokens >= self.committed_tokens {
            return Ok(0);
        }
        let keep = self.layout.needed_bytes_per_plane_for_tokens(keep_tokens)?;
        let delta = sink.shrink_planes(&keep)?;
        self.committed_tokens = keep_tokens;
        Ok(delta)
    }

    /// Shrink paged planes to `keep_pages`. Failure leaves the watermark unchanged.
    pub fn shrink_pages(
        &mut self,
        keep_pages: usize,
        sink: &mut dyn SlabCommitSink,
    ) -> Result<usize, String> {
        self.require_paged_layout()?;
        let max_pages = self.max_physical_pages()?;
        if keep_pages > max_pages {
            return Err(format!(
                "keep pages {keep_pages} exceed layout max physical pages {max_pages}"
            ));
        }
        if keep_pages >= self.committed_pages {
            return Ok(0);
        }
        let keep = self.layout.needed_bytes_per_plane_for_pages(keep_pages)?;
        let delta = sink.shrink_planes(&keep)?;
        self.committed_pages = keep_pages;
        Ok(delta)
    }

    fn require_paged_layout(&self) -> Result<(), String> {
        if self.layout.planes.is_empty()
            || self.layout.planes.iter().any(|plane| {
                !matches!(plane.indexing, PlaneIndexing::PerPhysicalPage { .. })
            })
        {
            return Err("shrink_pages requires every plane to use PerPhysicalPage indexing".into());
        }
        Ok(())
    }

    fn max_physical_pages(&self) -> Result<usize, String> {
        self.layout
            .planes
            .first()
            .map(|plane| plane.max_rows)
            .ok_or_else(|| "paged layout has no planes".into())
    }
}

fn require_nonzero(name: &str, value: usize) -> Result<(), String> {
    if value == 0 {
        Err(format!("{name} must be nonzero"))
    } else {
        Ok(())
    }
}

fn validate_granularity(granularity_bytes: usize) -> Result<(), String> {
    if granularity_bytes == 0 || !granularity_bytes.is_power_of_two() {
        Err(format!(
            "VMM granularity {granularity_bytes} must be a nonzero power of two"
        ))
    } else {
        Ok(())
    }
}

fn checked_mul(a: usize, b: usize, what: &str) -> Result<usize, String> {
    a.checked_mul(b)
        .ok_or_else(|| format!("{what} overflow: {a} * {b}"))
}

fn bf16_row_bytes(kv_heads: usize, head_dim: usize) -> Result<usize, String> {
    let channels = checked_mul(kv_heads, head_dim, "KV channels")?;
    checked_mul(channels, 2, "BF16 KV row bytes")
}

fn muse_global_row_bytes(
    kv_heads: usize,
    head_dim: usize,
    format: KvStorageFormat,
) -> Result<usize, String> {
    let channels = checked_mul(kv_heads, head_dim, "Muse global KV channels")?;
    match format {
        KvStorageFormat::Bf16 => checked_mul(channels, 2, "Muse BF16 KV row bytes"),
        KvStorageFormat::Nvfp4 => {
            // Matches muse_glimmer/v2_adapter.rs: E2M1 payload plus one FP8 scale per 16 channels.
            if !channels.is_multiple_of(16) {
                return Err(format!(
                    "Muse NVFP4 rows of {channels} channels are not a multiple of 16"
                ));
            }
            let payload = channels / 2;
            let scales = channels / 16;
            payload
                .checked_add(scales)
                .ok_or_else(|| format!("Muse NVFP4 KV row bytes overflow for {channels} channels"))
        }
        KvStorageFormat::Fp8E4m3 => Err(
            "Muse Glimmer global KV supports Bf16 and Nvfp4; Fp8E4m3 is not a Muse global format"
                .into(),
        ),
    }
}

fn make_plane(
    layer_index: usize,
    kind: KvPlaneKind,
    row_bytes: usize,
    max_rows: usize,
    indexing: PlaneIndexing,
    granularity_bytes: usize,
) -> Result<SlabPlaneSpec, String> {
    if row_bytes == 0 {
        return Err("KV plane row_bytes must be nonzero".into());
    }
    if max_rows == 0 {
        return Err("KV plane max_rows must be nonzero".into());
    }
    match indexing {
        PlaneIndexing::BlockRatio { tokens_per_block } => {
            require_nonzero("tokens_per_block", tokens_per_block)?;
        }
        PlaneIndexing::PerPhysicalPage { page_tokens } => {
            require_nonzero("page_tokens", page_tokens)?;
        }
        PlaneIndexing::PerToken => {}
    }
    let unaligned = checked_mul(row_bytes, max_rows, "KV plane unaligned bytes")?;
    let reserved_bytes = align_up_granule(unaligned, granularity_bytes)?;
    Ok(SlabPlaneSpec {
        layer_index,
        kind,
        row_bytes,
        max_rows,
        reserved_bytes,
        indexing,
    })
}

fn kv_pair_layout(
    model_family: &'static str,
    format: KvStorageFormat,
    num_layers: usize,
    row_bytes: usize,
    max_seq_len: usize,
    granularity_bytes: usize,
) -> Result<KvSlabLayout, String> {
    let mut planes = Vec::with_capacity(num_layers.saturating_mul(2));
    for layer_index in 0..num_layers {
        planes.push(make_plane(
            layer_index,
            KvPlaneKind::Key,
            row_bytes,
            max_seq_len,
            PlaneIndexing::PerToken,
            granularity_bytes,
        )?);
        planes.push(make_plane(
            layer_index,
            KvPlaneKind::Value,
            row_bytes,
            max_seq_len,
            PlaneIndexing::PerToken,
            granularity_bytes,
        )?);
    }
    finish_layout(
        model_family,
        format,
        granularity_bytes,
        BSSD_V2_PAGE_TOKENS,
        max_seq_len,
        planes,
    )
}

fn finish_layout(
    model_family: &'static str,
    format: KvStorageFormat,
    granularity_bytes: usize,
    page_tokens: usize,
    max_tokens: usize,
    planes: Vec<SlabPlaneSpec>,
) -> Result<KvSlabLayout, String> {
    if planes.is_empty() {
        return Err("KV slab layout must contain at least one plane".into());
    }
    let mut reserved = 0usize;
    let mut eager = 0usize;
    for plane in &planes {
        reserved = reserved
            .checked_add(plane.reserved_bytes)
            .ok_or_else(|| "total reserved KV slab bytes overflow usize".to_string())?;
        let plane_eager = checked_mul(plane.row_bytes, plane.max_rows, "eager KV plane bytes")?;
        eager = eager
            .checked_add(plane_eager)
            .ok_or_else(|| "total eager KV slab bytes overflow usize".to_string())?;
    }
    if reserved == 0 || eager == 0 {
        return Err("KV slab layout reserved and eager sizes must be nonzero".into());
    }
    Ok(KvSlabLayout {
        model_family,
        format,
        granularity_bytes,
        page_tokens,
        max_tokens,
        planes,
    })
}

fn rows_for_tokens(indexing: PlaneIndexing, tokens: usize) -> Result<usize, String> {
    match indexing {
        PlaneIndexing::PerToken => Ok(tokens),
        PlaneIndexing::BlockRatio { tokens_per_block } => {
            if tokens_per_block == 0 {
                return Err("tokens_per_block must be nonzero".into());
            }
            Ok(tokens.div_ceil(tokens_per_block))
        }
        PlaneIndexing::PerPhysicalPage { page_tokens } => {
            if page_tokens == 0 {
                return Err("page_tokens must be nonzero".into());
            }
            Ok(tokens.div_ceil(page_tokens))
        }
    }
}

fn aligned_plane_bytes(
    rows: usize,
    row_bytes: usize,
    reserved_bytes: usize,
    granularity_bytes: usize,
) -> Result<usize, String> {
    let raw = checked_mul(rows, row_bytes, "needed KV plane bytes")?;
    let aligned = align_up_granule(raw, granularity_bytes)?;
    Ok(aligned.min(reserved_bytes))
}

fn sum_bytes(values: &[usize]) -> Result<usize, String> {
    let mut total = 0usize;
    for &value in values {
        total = total
            .checked_add(value)
            .ok_or_else(|| "committed KV slab bytes overflow usize".to_string())?;
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: usize = DEFAULT_VMM_GRANULE_BYTES;

    struct RecordingSink {
        commit_calls: usize,
        shrink_calls: usize,
        last_commit: Vec<usize>,
        last_shrink: Vec<usize>,
        fail_commit: bool,
        fail_shrink: bool,
    }

    impl RecordingSink {
        fn new() -> Self {
            Self {
                commit_calls: 0,
                shrink_calls: 0,
                last_commit: Vec::new(),
                last_shrink: Vec::new(),
                fail_commit: false,
                fail_shrink: false,
            }
        }
    }

    impl SlabCommitSink for RecordingSink {
        fn commit_planes(&mut self, needed_bytes_per_plane: &[usize]) -> Result<usize, String> {
            self.commit_calls += 1;
            self.last_commit = needed_bytes_per_plane.to_vec();
            if self.fail_commit {
                Err("commit failed".into())
            } else {
                Ok(needed_bytes_per_plane.iter().copied().sum())
            }
        }

        fn shrink_planes(&mut self, keep_bytes_per_plane: &[usize]) -> Result<usize, String> {
            self.shrink_calls += 1;
            self.last_shrink = keep_bytes_per_plane.to_vec();
            if self.fail_shrink {
                Err("shrink failed".into())
            } else {
                Ok(keep_bytes_per_plane.iter().copied().sum())
            }
        }
    }

    fn muse_bf16() -> KvSlabLayout {
        KvSlabLayout::muse_glimmer_global(13, 2, 128, KvStorageFormat::Bf16, 65_536, G).unwrap()
    }

    fn qwen4_lane() -> KvSlabLayout {
        KvSlabLayout::qwen4_single_lane(10, 2, 256, 128, 4, 262_144, G).unwrap()
    }

    fn qwen4_pages() -> KvSlabLayout {
        KvSlabLayout::qwen4_paged_pool(10, 2, 256, 64, 32, G).unwrap()
    }

    #[test]
    fn align_up_granule_edge_cases() {
        assert_eq!(align_up_granule(0, G).unwrap(), 0);
        assert_eq!(align_up_granule(G, G).unwrap(), G);
        assert_eq!(align_up_granule(G + 1, G).unwrap(), 2 * G);
        assert_eq!(align_up_granule(1, 1).unwrap(), 1);
        assert!(align_up_granule(8, 3).is_err());
        assert!(align_up_granule(8, 0).is_err());
        assert!(align_up_granule(usize::MAX, 2).is_err());
        assert!(align_up_granule(0, 0).is_err());
        assert!(align_up_granule(0, 3).is_err());
    }

    #[test]
    fn muse_glimmer_global_row_bytes_match_v2_adapter() {
        let bf16 = muse_bf16();
        assert_eq!(bf16.format, KvStorageFormat::Bf16);
        assert_eq!(bf16.page_tokens, BSSD_V2_PAGE_TOKENS);
        assert_eq!(bf16.planes.len(), 26);
        assert!(bf16.planes.iter().all(|plane| plane.row_bytes == 512));
        assert!(bf16
            .planes
            .iter()
            .all(|plane| plane.indexing == PlaneIndexing::PerToken));
        assert_eq!(bf16.planes[0].kind, KvPlaneKind::Key);
        assert_eq!(bf16.planes[1].kind, KvPlaneKind::Value);
        assert_eq!(bf16.planes[0].layer_index, 0);
        assert_eq!(bf16.planes[2].layer_index, 1);

        let nvfp4 =
            KvSlabLayout::muse_glimmer_global(13, 2, 128, KvStorageFormat::Nvfp4, 65_536, G)
                .unwrap();
        assert_eq!(nvfp4.format, KvStorageFormat::Nvfp4);
        assert!(nvfp4.planes.iter().all(|plane| plane.row_bytes == 144));

        let err = KvSlabLayout::muse_glimmer_global(13, 2, 128, KvStorageFormat::Fp8E4m3, 65_536, G)
            .unwrap_err();
        assert!(err.contains("Fp8E4m3"), "{err}");
    }

    #[test]
    fn qwen4_single_lane_row_bytes_match_v2() {
        let layout = qwen4_lane();
        assert_eq!(layout.format, KvStorageFormat::Bf16);
        assert_eq!(layout.planes.len(), 30);
        for layer in 0..10 {
            let key = &layout.planes[layer * 3];
            let value = &layout.planes[layer * 3 + 1];
            let indexer = &layout.planes[layer * 3 + 2];
            assert_eq!(key.kind, KvPlaneKind::Key);
            assert_eq!(value.kind, KvPlaneKind::Value);
            assert_eq!(indexer.kind, KvPlaneKind::IndexerBlockKeys);
            assert_eq!(key.row_bytes, 1024);
            assert_eq!(value.row_bytes, 1024);
            assert_eq!(indexer.row_bytes, 256);
            assert_eq!(key.indexing, PlaneIndexing::PerToken);
            assert_eq!(
                indexer.indexing,
                PlaneIndexing::BlockRatio {
                    tokens_per_block: 4
                }
            );
            assert_eq!(indexer.max_rows, 262_144usize.div_ceil(4));
        }
        // Independent slabs: one K plane reserves only its own aligned capacity.
        let one_k = align_up_granule(1024 * 262_144, G).unwrap();
        assert_eq!(layout.planes[0].reserved_bytes, one_k);
        assert!(layout.planes[0].reserved_bytes < layout.total_reserved_bytes());
    }

    #[test]
    fn qwen4_paged_pool_row_bytes_match_batch_pool() {
        let layout = qwen4_pages();
        assert_eq!(layout.page_tokens, 64);
        assert_eq!(layout.max_tokens, 32 * 64);
        assert_eq!(layout.planes.len(), 20);
        let page_row = 64 * 2 * 256 * 2;
        assert_eq!(page_row, 64 * 1024);
        for plane in &layout.planes {
            assert_eq!(plane.row_bytes, page_row);
            assert_eq!(plane.max_rows, 32);
            assert_eq!(
                plane.indexing,
                PlaneIndexing::PerPhysicalPage { page_tokens: 64 }
            );
        }
        let needed = layout.needed_bytes_per_plane_for_pages(3).unwrap();
        let aligned = align_up_granule(3 * page_row, G).unwrap();
        assert!(needed.iter().all(|&bytes| bytes == aligned));

        let contiguous = qwen4_lane();
        let err = contiguous
            .needed_bytes_per_plane_for_pages(1)
            .unwrap_err();
        assert!(err.contains("PerPhysicalPage"), "{err}");
    }

    #[test]
    fn qwen35_full_attention_fp8_row_bytes_match_v2_adapter() {
        let layout = KvSlabLayout::qwen35_full_attention(16, 4, 256, 32_768, G).unwrap();
        assert_eq!(layout.format, KvStorageFormat::Fp8E4m3);
        assert_eq!(layout.planes.len(), 32);
        assert!(layout.planes.iter().all(|plane| plane.row_bytes == 1024));
        assert!(layout
            .planes
            .iter()
            .all(|plane| plane.indexing == PlaneIndexing::PerToken));
    }

    #[test]
    fn qwen3_moe_bf16_row_bytes_match_v2() {
        let layout = KvSlabLayout::qwen3_moe(48, 4, 128, 8_192, G).unwrap();
        assert_eq!(layout.format, KvStorageFormat::Bf16);
        assert_eq!(layout.planes.len(), 96);
        assert!(layout.planes.iter().all(|plane| plane.row_bytes == 4 * 128 * 2));
    }

    #[test]
    fn inkling2_bf16_row_bytes_match_v2() {
        let layout = KvSlabLayout::inkling2(8, 2, 128, 4_096, G).unwrap();
        assert_eq!(layout.format, KvStorageFormat::Bf16);
        assert_eq!(layout.model_family, "inkling2");
        assert_eq!(layout.planes.len(), 16);
        assert!(layout.planes.iter().all(|plane| plane.row_bytes == 2 * 128 * 2));
    }

    #[test]
    fn real_shape_savings_exceed_eighty_percent_at_4k() {
        let muse = muse_bf16().savings_summary(4_096).unwrap();
        assert!(
            muse.saved_ratio > 0.80,
            "muse saved_ratio {} eager {} committed {}",
            muse.saved_ratio,
            muse.eager_bytes,
            muse.vmm_committed_bytes
        );
        assert_eq!(
            muse.saved_bytes,
            muse.eager_bytes.saturating_sub(muse.vmm_committed_bytes)
        );
        assert_eq!(muse.eager_bytes, muse_bf16().eager_unaligned_bytes());
        assert_eq!(muse.reserved_virtual_bytes, muse_bf16().total_reserved_bytes());

        let qwen4 = qwen4_lane().savings_summary(4_096).unwrap();
        assert!(
            qwen4.saved_ratio > 0.80,
            "qwen4 saved_ratio {} eager {} committed {}",
            qwen4.saved_ratio,
            qwen4.eager_bytes,
            qwen4.vmm_committed_bytes
        );
    }

    #[test]
    fn bssd_v2_restore_byte_calculation() {
        let layout = muse_bf16();
        let full_pages = 3;
        let tail_tokens = 7;
        let total = full_pages * BSSD_V2_PAGE_TOKENS + tail_tokens;
        assert_eq!(
            layout
                .committed_bytes_for_bssd_restore(full_pages, tail_tokens)
                .unwrap(),
            layout.committed_bytes_for_tokens(total).unwrap()
        );
        assert!(layout
            .committed_bytes_for_bssd_restore(usize::MAX, 1)
            .is_err());
        assert!(layout
            .committed_bytes_for_bssd_restore(layout.max_tokens / BSSD_V2_PAGE_TOKENS, 1)
            .is_err());
        assert_eq!(
            layout.committed_bytes_for_bssd_restore(0, 0).unwrap(),
            0
        );
    }

    #[test]
    fn watermark_ensure_tokens_fast_path_growth_and_error() {
        let layout = KvSlabLayout::qwen3_moe(2, 2, 128, 1_024, G).unwrap();
        let mut watermark = KvCommitWatermark::new(layout);
        let mut sink = RecordingSink::new();

        assert_eq!(watermark.ensure_tokens(0, &mut sink).unwrap(), 0);
        assert_eq!(sink.commit_calls, 0);

        let first = watermark.ensure_tokens(16, &mut sink).unwrap();
        assert!(first > 0);
        assert_eq!(sink.commit_calls, 1);
        assert_eq!(watermark.committed_tokens(), 16);
        assert_eq!(
            sink.last_commit,
            watermark
                .layout()
                .needed_bytes_per_plane_for_tokens(16)
                .unwrap()
        );

        assert_eq!(watermark.ensure_tokens(16, &mut sink).unwrap(), 0);
        assert_eq!(watermark.ensure_tokens(8, &mut sink).unwrap(), 0);
        assert_eq!(sink.commit_calls, 1);

        watermark.ensure_tokens(64, &mut sink).unwrap();
        assert_eq!(sink.commit_calls, 2);
        assert_eq!(watermark.committed_tokens(), 64);

        sink.fail_commit = true;
        let err = watermark.ensure_tokens(128, &mut sink).unwrap_err();
        assert!(err.contains("commit failed"), "{err}");
        assert_eq!(watermark.committed_tokens(), 64);
        assert_eq!(sink.commit_calls, 3);
    }

    #[test]
    fn watermark_pages_shrink_regrow_and_error() {
        let layout = qwen4_pages();
        let mut watermark = KvCommitWatermark::new(layout);
        let mut sink = RecordingSink::new();

        watermark.ensure_physical_pages(4, &mut sink).unwrap();
        assert_eq!(watermark.committed_pages(), 4);
        assert_eq!(sink.commit_calls, 1);
        assert_eq!(watermark.ensure_physical_pages(4, &mut sink).unwrap(), 0);
        assert_eq!(sink.commit_calls, 1);

        sink.fail_commit = true;
        assert!(watermark.ensure_physical_pages(8, &mut sink).is_err());
        assert_eq!(watermark.committed_pages(), 4);
        sink.fail_commit = false;

        watermark.ensure_physical_pages(8, &mut sink).unwrap();
        assert_eq!(watermark.committed_pages(), 8);

        watermark.shrink_pages(3, &mut sink).unwrap();
        assert_eq!(watermark.committed_pages(), 3);
        assert_eq!(sink.shrink_calls, 1);
        assert_eq!(watermark.shrink_pages(3, &mut sink).unwrap(), 0);
        assert_eq!(sink.shrink_calls, 1);

        sink.fail_shrink = true;
        assert!(watermark.shrink_pages(1, &mut sink).is_err());
        assert_eq!(watermark.committed_pages(), 3);
        sink.fail_shrink = false;

        watermark.ensure_physical_pages(6, &mut sink).unwrap();
        assert_eq!(watermark.committed_pages(), 6);

        let mut tokens = KvCommitWatermark::new(muse_bf16());
        tokens.ensure_tokens(200, &mut sink).unwrap();
        tokens.shrink_tokens(50, &mut sink).unwrap();
        assert_eq!(tokens.committed_tokens(), 50);
        tokens.ensure_tokens(90, &mut sink).unwrap();
        assert_eq!(tokens.committed_tokens(), 90);
        sink.fail_shrink = true;
        assert!(tokens.shrink_tokens(10, &mut sink).is_err());
        assert_eq!(tokens.committed_tokens(), 90);
        assert!(tokens.shrink_pages(1, &mut sink).is_err());
    }

    #[test]
    fn ensure_bssd_restore_commits_pages_plus_tail() {
        let layout = muse_bf16();
        let mut watermark = KvCommitWatermark::new(layout);
        let mut sink = RecordingSink::new();
        let full_pages = 2;
        let tail_tokens = 5;
        let total = full_pages * BSSD_V2_PAGE_TOKENS + tail_tokens;
        watermark
            .ensure_bssd_restore(full_pages, tail_tokens, &mut sink)
            .unwrap();
        assert_eq!(watermark.committed_tokens(), total);
        assert_eq!(sink.commit_calls, 1);
        assert_eq!(
            sink.last_commit,
            watermark
                .layout()
                .needed_bytes_per_plane_for_tokens(total)
                .unwrap()
        );
        let needed = watermark
            .layout()
            .needed_bytes_per_plane_for_tokens(total)
            .unwrap();
        assert!(needed.iter().all(|&bytes| bytes > 0 && bytes % G == 0));
    }

    #[test]
    fn constructor_rejects_invalid_inputs_and_overflow() {
        assert!(KvSlabLayout::muse_glimmer_global(1, 0, 128, KvStorageFormat::Bf16, 64, G).is_err());
        assert!(KvSlabLayout::muse_glimmer_global(1, 2, 0, KvStorageFormat::Bf16, 64, G).is_err());
        assert!(KvSlabLayout::qwen4_single_lane(1, 2, 256, 128, 0, 64, G).is_err());
        assert!(KvSlabLayout::qwen4_paged_pool(1, 2, 256, 0, 8, G).is_err());
        assert!(KvSlabLayout::qwen35_full_attention(1, 4, 256, 64, 0).is_err());
        assert!(KvSlabLayout::qwen3_moe(1, 4, 128, 64, 3).is_err());
        assert!(KvSlabLayout::inkling2(0, 2, 128, 64, G).is_err());
        assert!(KvSlabLayout::muse_glimmer_global(
            1,
            2,
            128,
            KvStorageFormat::Bf16,
            usize::MAX,
            G
        )
        .is_err());
        assert!(KvSlabLayout::qwen4_paged_pool(1, 2, 256, 64, usize::MAX, G).is_err());
        assert!(KvSlabLayout::muse_glimmer_global(1, 1, 8, KvStorageFormat::Nvfp4, 64, G).is_err());

        let layout = muse_bf16();
        assert!(layout.needed_bytes_per_plane_for_tokens(layout.max_tokens + 1).is_err());
        let mut watermark = KvCommitWatermark::new(layout);
        let mut sink = RecordingSink::new();
        assert!(watermark.shrink_tokens(70_000, &mut sink).is_err());
        assert!(watermark.ensure_bssd_restore(usize::MAX, 1, &mut sink).is_err());
        assert_eq!(watermark.committed_tokens(), 0);
        assert_eq!(sink.commit_calls, 0);
    }

    #[test]
    fn savings_ratio_is_zero_when_eager_bytes_are_zero() {
        let savings = KvSlabSavings {
            eager_bytes: 0,
            reserved_virtual_bytes: 0,
            vmm_committed_bytes: 0,
            saved_bytes: 0,
            saved_ratio: 0.0,
        };
        assert_eq!(savings.saved_ratio, 0.0);
        let layout = muse_bf16();
        let at_zero = layout.savings_summary(0).unwrap();
        assert_eq!(at_zero.vmm_committed_bytes, 0);
        assert_eq!(at_zero.saved_bytes, at_zero.eager_bytes);
        assert_eq!(at_zero.saved_ratio, 1.0);
    }

    #[test]
    fn vmm_denied_count_increments_when_budget_denies_commit() {
        use bare_runtime::vmm_budget::VmmBudgetPolicy;

        assert_eq!(vmm_denied_count(None), 0);

        let tight = VmmBudgetPolicy {
            max_mem_bytes: Some(1),
            os_reserve_bytes: Some(0),
            fixed_resident_bytes: 0,
            max_virtual_bytes: None,
            check_live_meminfo: false,
        };
        let tracker = VmmBudgetTracker::new(tight).unwrap();
        assert_eq!(vmm_denied_count(Some(&tracker)), 0);
        // Ceiling is 1 byte, so a 2-byte commit is denied (`projected > ceiling`).
        assert!(tracker.try_reserve_commit(2).is_err());
        assert_eq!(vmm_denied_count(Some(&tracker)), 1);
        assert!(tracker.try_reserve_commit(2).is_err());
        assert_eq!(vmm_denied_count(Some(&tracker)), 2);
    }
}
