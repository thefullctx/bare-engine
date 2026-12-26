//! Native two-pass SoloSpec with NVIDIA's Qwen3.8 LiteTree head.
//! Only the draft pass sees the adapter and the bidirectional mask block.
use super::*;
use crate::{DType, SafetensorsArchive};
use bare_cuda::kernels::InklingKernels;
use bare_cuda::qwen35_kernels::solo::*;
use sha2::{Digest, Sha256};
mod transitions;
use transitions::Transitions;

const BLOCK: usize = 32;
const K: usize = 20;
pub(super) const MASK: u32 = 248063;
const ADAPTER_HASH: &str = "a8c07111557f60dbfb6fa4e1bece2b190c51642e7afb17a08d4fa15d354b4036";
const HEAD_HASH: &str = "7d72bf77a43307689bc143a4146c797711ee59ba44f6830c8f2e330d83b8a43f";
const EMBED_HASH: &str = "a158f24c6ad72736067768b4255e70a384e2e931f601b12f853e98ce83ec6bbe";
const SCORE_BYTES: usize = BLOCK * VOCAB * 4;
// Append one packed recurrence instruction per node to the attention paths.
const PATH_WORDS: usize = BLOCK * (BLOCK + 1);
const PATH_BYTES: usize = (PATH_WORDS + BLOCK) * 4;
const DELTAS: usize = 48 * DELTA_BYTES;

// The temporary tree may extend beyond the caller's context, but never
// beyond the model's positional range. Leave invalid limits for estimate().
fn kv_capacity(limit: usize, model_max: usize) -> usize {
    if (1..=model_max).contains(&limit) {
        limit.saturating_add(BLOCK - 1).min(model_max)
    } else {
        limit
    }
}

impl Qwen35Binding<'_> {
    pub(in crate::qwen35) fn estimate_solo(
        &self,
        limit: usize,
        chunk: usize,
    ) -> Result<(usize, MemoryEstimate), String> {
        let stride = kv_capacity(limit, self.max_context);
        let mut plan = self.estimate(stride, chunk.max(BLOCK))?;
        // Host history shares the GB10 memory budget, but only stores consumed IDs.
        let history = limit
            .checked_mul(size_of::<u32>())
            .ok_or("SoloSpec history size overflow")?;
        plan.total_bytes = plan
            .total_bytes
            .checked_add(history as u64)
            .ok_or("SoloSpec memory size overflow")?;
        Ok((stride, plan))
    }
}

fn check_hash(name: &str, data: &[u8], expected: &str) -> Result<(), String> {
    let hash = format!("{:x}", Sha256::digest(data));
    if hash != expected {
        return Err(format!(
            "SoloSpec {name} SHA-256 mismatch: expected {expected}, got {hash}"
        ));
    }
    Ok(())
}

pub(super) struct Pair {
    adapter: SafetensorsArchive,
    head: SafetensorsArchive,
    arena_bytes: usize,
}

impl Pair {
    pub(super) fn open(
        path: &Path,
        binding: &Qwen35Binding,
        plan: &mut MemoryEstimate,
    ) -> Result<Self, String> {
        // Bind the scale, mask recipe and scorer geometry to the released pair.
        for (file, hash) in [
            (
                "adapter_config.json",
                "614342c0c09ffa0d1c029a15606735abc4a1e4472df92ec05c638af7c3242b9c",
            ),
            (
                "litetree/config.json",
                "29129f46ec432d16d4aeb2cdcf5157fb009ddbca275458ddf47e9e6d58faaaf9",
            ),
        ] {
            let name = file;
            let file = path.join(file);
            let bytes = std::fs::read(&file).map_err(|e| format!("{}: {e}", file.display()))?;
            check_hash(name, &bytes, hash)?;
        }
        let adapter = SafetensorsArchive::open(path.join("adapter_model.safetensors"))?;
        let head = SafetensorsArchive::open(path.join("litetree/head.safetensors"))?;
        check_hash("adapter", adapter.raw_file_slice(), ADAPTER_HASH)?;
        check_hash("LiteTree", head.raw_file_slice(), HEAD_HASH)?;
        check_hash(
            "target embedding",
            binding.tensor(binding.weights().embed).view.data,
            EMBED_HASH,
        )?;
        // The large projection matrices are narrowed on upload. Reserve one
        // aligned arena and bound peak staging by the largest Wh/Wu/Wv matrix.
        let mut arena_bytes = 0usize;
        for archive in [&adapter, &head] {
            for name in archive.names() {
                let view = archive.get(name)?;
                view.expect_dtype(DType::F32)?;
                let bf16 = std::ptr::eq(archive, &adapter) || PROJECTIONS.contains(&name);
                arena_bytes += (view.numel() * if bf16 { 2 } else { 4 }).next_multiple_of(256);
            }
        }
        plan.total_bytes += [
            arena_bytes,
            SCORE_BYTES,
            DELTAS,
            PATH_BYTES,
            WORK_BYTES,
            TOP_BYTES,
            LATTICE_BYTES,
            Transitions::BYTES,
        ]
        .iter()
        .map(|n| n.next_multiple_of(256) as u64)
        .sum::<u64>();
        plan.upload_peak_bytes = plan
            .upload_peak_bytes
            .max(plan.total_bytes + (512 * HIDDEN * 2) as u64);
        Ok(Self {
            adapter,
            head,
            arena_bytes,
        })
    }

    pub(super) fn load(self, e: &Qwen35Engine) -> Result<Solo, String> {
        let alloc = |n| DeviceBuffer::alloc(n).map_err(cuda);
        let managed = |n| DeviceBuffer::alloc_managed(n).map_err(cuda);
        let arena = alloc(self.arena_bytes)?;
        let mut offset = 0;
        let mut upload =
            |archive: &SafetensorsArchive, name: &str, narrow: bool| -> Result<u64, String> {
                let view = archive.get(name)?;
                let converted;
                let bytes = if narrow {
                    converted = view
                        .data
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&x| {
                            let bits = u32::from_le_bytes(x);
                            ((bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) >> 16) as u16
                        })
                        .map(u16::to_le_bytes)
                        .collect::<Vec<_>>();
                    converted.as_flattened()
                } else {
                    view.data
                };
                let ptr = arena.as_device_ptr() + offset as u64;
                offset += bytes.len().next_multiple_of(256);
                if offset > self.arena_bytes {
                    return Err("SoloSpec arena overflow".into());
                }
                copy_to_device_sync(ptr, bytes).map_err(cuda)?;
                Ok(ptr)
            };
        let mut lora = [[0; 2]; LAYERS];
        for (i, layer) in e.weights.layers.iter().enumerate() {
            let proj = match layer.attention {
                Attention::Linear(_) => "linear_attn.out_proj",
                Attention::Full(_) => "self_attn.o_proj",
            };
            for (slot, (side, shape)) in [("A", [128, 6144]), ("B", [5120, 128])].iter().enumerate()
            {
                let name = format!("base_model.model.model.layers.{i}.{proj}.lora_{side}.weight");
                self.adapter.get(&name)?.expect_shape(shape)?;
                lora[i][slot] = upload(&self.adapter, &name, true)?;
            }
        }
        let mut projections = [0; 4];
        for (ptr, name) in projections.iter_mut().zip(PROJECTIONS) {
            *ptr = upload(&self.head, name, true)?;
        }
        let mut head = [0; 13];
        for (ptr, name) in head.iter_mut().zip([
            "M.weight",
            "T",
            "Wm.weight",
            "bn",
            "eq",
            "g",
            "gh",
            "log_a",
            "mlp.0.bias",
            "mlp.0.weight",
            "mlp.2.bias",
            "mlp.2.weight",
            "q.weight",
        ]) {
            *ptr = upload(&self.head, name, false)?;
        }
        Ok(Solo {
            graphs: std::array::from_fn(|_| (0..LAYERS).map(|_| Default::default()).collect()),
            dense: InklingKernels::load().map_err(cuda)?,
            _arena: arena,
            lora,
            projections,
            head,
            scores: managed(SCORE_BYTES)?,
            paths: managed(PATH_BYTES)?,
            deltas: alloc(DELTAS)?,
            work: alloc(WORK_BYTES)?,
            top: managed(TOP_BYTES)?,
            lattice: managed(LATTICE_BYTES)?,
            history: Vec::with_capacity(e.capacity),
            transitions: Transitions::default(),
            lookup_hits: 0,
            block: None,
            proposed: 0,
            accepted: 0,
        })
    }
}

const PROJECTIONS: [&str; 4] = ["Wu.weight", "Wv.weight", "w.weight", "Wh.weight"];

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Pass {
    Draft,
    Verify,
}

struct Tree {
    tokens: Vec<u32>,
    // Adapter top-1 IDs in position order, independent of LiteTree node order.
    // Lookup trees never inherit a previous adapter's predictions.
    predictions: [u32; BLOCK - 1],
    // Depth, followed by the indices from root through this node, inclusive.
    paths: [[u32; BLOCK + 1]; BLOCK],
}

impl Tree {
    fn new(root: u32) -> Self {
        Self {
            tokens: vec![root],
            predictions: [MASK; BLOCK - 1],
            paths: [[0; BLOCK + 1]; BLOCK],
        }
    }
    fn push(&mut self, parent: usize, token: u32) {
        let node = self.tokens.len();
        self.tokens.push(token);
        let mut path = self.paths[parent];
        path[0] += 1;
        path[path[0] as usize + 1] = node as u32;
        self.paths[node] = path;
    }

    /// The nodes for `bare xray`.
    fn proposal(&self, source: Source) -> Proposal {
        let parents: Vec<i32> = (0..self.tokens.len())
            .map(|node| match self.paths[node] {
                [0, ..] => -1,
                path => path[path[0] as usize] as i32,
            })
            .collect();
        Proposal::rows(&self.tokens, Some(&parents), |_| source)
    }

    // When the current suffix repeats verbatim, verify its previous
    // continuation directly. A match can overlap the suffix (periodic text).
    fn lookup(history: &[u32]) -> Option<Self> {
        const MATCH: usize = 16;
        let suffix = history.last_chunk::<MATCH>()?;
        let start = history[..history.len() - 1]
            .windows(MATCH)
            .rposition(|window| window == suffix)?;
        let continuation = &history[start + MATCH..];
        let mut tree = Self::new(suffix[MATCH - 1]);
        for (parent, &token) in continuation.iter().cycle().take(BLOCK - 1).enumerate() {
            tree.push(parent, token);
        }
        Some(tree)
    }

    // Visit smaller subtrees first, then let the largest child overwrite
    // its parent's state. Each extra slot at least halves the subtree size:
    // 32 -> 15 -> 7 -> 3 -> 1. Keep original node IDs for attention and KV.
    fn recurrence_order(&self) -> [u32; BLOCK] {
        let mut children: [Vec<usize>; BLOCK] = std::array::from_fn(|_| Vec::new());
        let mut size = [1; BLOCK];
        for node in (1..BLOCK).rev() {
            let path = &self.paths[node];
            let parent = path[path[0] as usize] as usize;
            children[parent].push(node);
            size[parent] += size[node];
        }
        let mut stack = vec![(0, 0u8, 0u8)];
        std::array::from_fn(|_| {
            let (node, src, dst) = stack.pop().unwrap();
            let kids = &mut children[node];
            kids.sort_unstable_by_key(|&child| size[child]);
            for (i, &child) in kids.iter().rev().enumerate() {
                stack.push((child, dst, dst + u8::from(i != 0)));
            }
            u32::from_le_bytes([node as u8, src, dst, 0])
        })
    }

    fn build(root: u32, ids: &[u32], scores: &[f32]) -> Result<Self, String> {
        if !scores.iter().all(|v| v.is_finite()) {
            return Err("non-finite LiteTree scores".into());
        }
        let mut tree = Self::new(root);
        tree.predictions = std::array::from_fn(|row| ids[row * K]);
        let mut cumulative = [0f64; BLOCK];
        let mut slots = [K; BLOCK];
        let mut used = [0u32; BLOCK];
        for node in 1..BLOCK {
            // Strict comparison visits tied edges in parent, then rank order.
            let mut best = (f64::NEG_INFINITY, 0, 0);
            for p in 0..node {
                let row = tree.paths[p][0] as usize;
                let start = (row * (K + 1) + slots[p]) * K;
                for rank in 0..K {
                    if used[p] & (1 << rank) == 0 {
                        let score = cumulative[p] + f64::from(scores[start + rank]);
                        if score > best.0 {
                            best = (score, p, rank);
                        }
                    }
                }
            }
            let (score, p, rank) = best;
            cumulative[node] = score;
            slots[node] = rank;
            used[p] |= 1 << rank;
            tree.push(p, ids[tree.paths[p][0] as usize * K + rank]);
        }
        Ok(tree)
    }
}

struct Verified {
    start: usize,
    tree: Tree,
    winners: [u32; BLOCK],
    path: Vec<usize>,
}

impl Verified {
    fn continues(&self, position: usize, root: u32) -> bool {
        position == self.start + self.path.len()
            && root == self.winners[self.path[self.path.len() - 1]]
    }

    // Seed up to half of the new draft with overlapping predictions. The
    // root replaces the prediction at its position; later rows are hints
    // only and must still go through both the adapter and the verifier.
    fn draft_ids(&self, position: usize, root: u32) -> [u32; BLOCK] {
        let mut ids = [MASK; BLOCK];
        ids[0] = root;
        let consumed = self.path.len();
        if self.continues(position, root) {
            let count = (BLOCK - 1).saturating_sub(consumed).min(BLOCK / 2);
            if count > 0 && self.tree.predictions[0] != MASK {
                ids[1..=count].copy_from_slice(&self.tree.predictions[consumed..consumed + count]);
                // Prefer the first (best-ranked) node's next-token prediction
                // at each covered depth. Even off-path winners are only hints.
                for (path, &winner) in self.tree.paths.iter().zip(&self.winners).rev() {
                    let depth = path[0] as usize;
                    if (consumed..consumed + count).contains(&depth) {
                        ids[1 + depth - consumed] = winner;
                    }
                }
            }
        }
        ids
    }
}

pub(super) struct Solo {
    pub(super) graphs: [Vec<std::sync::OnceLock<bare_cuda::CudaGraphExec>>; 2],
    dense: InklingKernels,
    _arena: DeviceBuffer,
    lora: [[u64; 2]; LAYERS],
    projections: [u64; 4],
    head: [u64; 13],
    scores: DeviceBuffer,
    paths: DeviceBuffer,
    deltas: DeviceBuffer,
    work: DeviceBuffer,
    top: DeviceBuffer,
    lattice: DeviceBuffer,
    // Only consumed inputs, including the current root during lookup.
    pub(super) history: Vec<u32>,
    transitions: Transitions,
    lookup_hits: usize,
    block: Option<Verified>,
    proposed: usize,
    accepted: usize,
}

impl Solo {
    pub(super) fn clear(&mut self) {
        self.history.clear();
        self.transitions.clear();
        self.lookup_hits = 0;
        self.block = None;
        self.proposed = 0;
        self.accepted = 0;
    }
    pub(super) fn paths(&self, pass: Pass) -> u64 {
        if pass == Pass::Draft {
            0
        } else {
            self.paths.as_device_ptr()
        }
    }
    pub(super) fn recurrence_order(&self) -> u64 {
        self.paths.as_device_ptr() + (PATH_WORDS * 4) as u64
    }
    pub(super) fn delta(&self, layer: usize) -> u64 {
        self.deltas.as_device_ptr() + (layer * DELTA_BYTES) as u64
    }
    pub(super) fn logits_at(&self, position: usize) -> Option<&[f32]> {
        let block = self.block.as_ref()?;
        let node = *block.path.get(position.checked_sub(block.start + 1)?)?;
        // Verification synchronizes before publishing; the next write
        // requires a mutable borrow and discards this block first.
        Some(unsafe { &self.scores.as_host_slice::<f32>()[node * VOCAB..(node + 1) * VOCAB] })
    }
}

impl Chunk<'_> {
    pub(super) fn add_lora(&self, layer: usize, gated: u64) -> Result<(), CudaError> {
        if self.solo == Some(Pass::Draft) {
            let s = self.e.solo.as_ref().unwrap();
            unsafe {
                self.e.kernels.solo_lora(
                    &self.e.stream,
                    &s.dense,
                    gated,
                    s.lora[layer],
                    self.branch,
                    self.scratch,
                )?;
            }
        }
        Ok(())
    }
}

impl Qwen35Engine {
    /// `None` when no SoloSpec weights are loaded. Each verification proposes
    /// every node except the root, including siblings off the accepted path.
    pub fn solospec_trees(&self) -> Option<usize> {
        self.solo.as_ref().map(|s| s.proposed / (BLOCK - 1))
    }

    /// Trees proposed from token history or verifier rows instead of the adapter.
    pub fn solospec_lookup_hits(&self) -> usize {
        self.solo.as_ref().map_or(0, |s| s.lookup_hits)
    }

    pub fn solospec_counts(&self) -> (usize, usize) {
        self.solo
            .as_ref()
            .map_or((0, 0), |s| (s.proposed, s.accepted))
    }

    fn solo_forward(&self, ids: &[u32], pass: Pass) -> Result<(), String> {
        let s = self.solo.as_ref().unwrap();
        let mut chunk = Chunk::new(self, BLOCK);
        chunk.solo = Some(pass);
        chunk.target(
            ids,
            self.position,
            false,
            LastLayerRows::All,
            &[],
            &mut |_, _| Ok(()),
        )?;
        chunk
            .norm(self.weights.final_norm, Some(chunk.branch))
            .map_err(cuda)?;
        let skip = usize::from(pass == Pass::Draft);
        let hidden = chunk.normed + skip as u64 * draft::ROW;
        unsafe {
            self.kernels
                .project_target(
                    &self.stream,
                    Some(hidden),
                    self.weights.lm_head.device(self),
                    (BLOCK - skip) as u32,
                    HIDDEN as u32,
                    VOCAB as u32,
                    chunk.scratch,
                    ProjectionOutput::LogitsF32(s.scores.as_device_ptr()),
                )
                .map_err(cuda)?;
            if pass == Pass::Draft {
                self.kernels
                    .solo_scores(
                        &self.stream,
                        &s.dense,
                        s.projections,
                        s.head,
                        self.ptr(self.weights.embed),
                        hidden,
                        s.scores.as_device_ptr(),
                        ids[0],
                        s.work.as_device_ptr(),
                        s.top.as_device_ptr(),
                        s.lattice.as_device_ptr(),
                    )
                    .map_err(cuda)?;
            } else {
                self.kernels
                    .solo_verify_top(
                        &self.stream,
                        s.scores.as_device_ptr(),
                        s.work.as_device_ptr(),
                        s.lattice.as_device_ptr(),
                    )
                    .map_err(cuda)?;
                solo_argmax(
                    &s.dense,
                    &self.stream,
                    s.scores.as_device_ptr(),
                    self.sampleable_vocab as i32,
                    VOCAB as i32,
                    s.work.as_device_ptr(),
                )
                .map_err(cuda)?;
            }
        }
        self.stream.synchronize().map_err(cuda)
    }

    fn draft_solo(&self, ids: &[u32; BLOCK]) -> Result<Tree, String> {
        self.solo_forward(ids, Pass::Draft)?;
        let s = self.solo.as_ref().unwrap();
        // Managed results are ready after solo_forward's synchronization.
        let top = unsafe { s.top.as_host_slice::<u32>() };
        let scores = unsafe { s.lattice.as_host_slice::<f32>() };
        let tokens: Vec<_> = top
            .as_chunks::<TOP_WORDS>()
            .0
            .iter()
            .flat_map(|row| row[..K].iter().copied())
            .collect();
        if tokens.iter().any(|&id| id == MASK || id as usize >= VOCAB) {
            return Err("invalid SoloSpec candidate".into());
        }
        Tree::build(ids[0], &tokens, scores)
    }

    fn verify_solo(&mut self, tree: Tree, remaining: usize) -> Result<(), String> {
        let s = self.solo.as_mut().unwrap();
        // The previous path commit must finish before these managed writes.
        let (paths, order) = unsafe { s.paths.as_host_slice_mut::<std::mem::MaybeUninit<u32>>() }
            .split_at_mut(PATH_WORDS);
        paths.write_copy_of_slice(tree.paths.as_flattened());
        order.write_copy_of_slice(&tree.recurrence_order());
        self.solo_forward(&tree.tokens, Pass::Verify)?;
        let s = self.solo.as_mut().unwrap();
        let mut bytes = [[0; 4]; BLOCK];
        copy_from_device_sync(bytes.as_flattened_mut(), s.work.as_device_ptr()).map_err(cuda)?;
        let winners = bytes.map(u32::from_ne_bytes);
        // The verifier pass has synchronized, and its argmax still comes
        // independently from the full, sampleable target vocabulary.
        // A first-round lookup may skip drafting, leaving the rest of the
        // lattice uninitialized. solo_verify_top writes exactly BLOCK rows.
        let top = unsafe {
            s.lattice.as_host_slice::<std::mem::MaybeUninit<u32>>()[..BLOCK * TOP_WORDS]
                .assume_init_ref()
        };
        s.transitions
            .record(&tree.tokens, top, self.sampleable_vocab);
        let mut path = vec![0];
        while path.len() < remaining {
            let parent = *path.last().unwrap();
            if is_generation_eos(winners[parent]) {
                break;
            }
            let Some(child) = (parent + 1..BLOCK).find(|&node| {
                let p = &tree.paths[node];
                p[p[0] as usize] as usize == parent && tree.tokens[node] == winners[parent]
            }) else {
                break;
            };
            path.push(child);
        }
        s.proposed += BLOCK - 1;
        s.accepted += path.len() - 1;
        s.block = Some(Verified {
            start: self.position,
            tree,
            winners,
            path,
        });
        Ok(())
    }

    // The logical cursor may stop anywhere (EOS, caller cancellation or
    // a forced token). Replay only consumed delta factors, never rejected KV.
    pub(super) fn finish_solo_block(&mut self) -> Result<(), String> {
        self.commit_solo_block().map(drop)
    }

    // Keep the CPU tree for proposal scoring while the GPU commits the path.
    fn commit_solo_block(&mut self) -> Result<Option<Verified>, String> {
        let Some(s) = &mut self.solo else {
            return Ok(None);
        };
        let Some(block) = s.block.take() else {
            return Ok(None);
        };
        let count = self.position - block.start;
        if count == 0 {
            return Ok(None);
        }
        let last = block.path[count - 1];
        unsafe {
            self.kernels
                .solo_commit(
                    &self.stream,
                    s.deltas.as_device_ptr(),
                    self.matrices.as_device_ptr(),
                    self.histories.as_device_ptr(),
                    self.kv.as_device_ptr(),
                    self.kv_capacity as u32,
                    block.start as u32,
                    s.paths.as_device_ptr() + (last * (BLOCK + 1) * 4) as u64,
                )
                .map_err(cuda)?;
        }
        Ok(Some(block))
    }

    pub(super) fn solo_step(&mut self, token: u32, remaining: usize) -> Result<u32, String> {
        if !self.valid
            || self.position == 0
            || self.position >= self.capacity
            || token as usize >= self.sampleable_vocab
        {
            return Err("invalid Qwen SoloSpec decode position or token".into());
        }
        let s = self.solo.as_mut().unwrap();
        if let Some(b) = &s.block {
            if let Some(&node) = b.path.get(self.position - b.start) {
                if b.tree.tokens[node] == token {
                    s.history.push(token);
                    self.position += 1;
                    return Ok(b.winners[node]);
                }
            }
        }
        let remaining = remaining.min(self.capacity - self.position);
        if remaining < 2 || self.kv_capacity - self.position < BLOCK {
            return self.decode_step(token);
        }
        self.ctx.set_current().map_err(cuda)?;
        self.valid = false;
        let previous = self.commit_solo_block()?;
        let s = self.solo.as_mut().unwrap();
        s.history.push(token);
        let lookup = Tree::lookup(&s.history).or_else(|| {
            let block = previous.as_ref()?;
            // Count accepted children across all verified trees, including
            // lookups. Keep drafting when paths average over five tokens.
            let rounds = s.proposed / (BLOCK - 1);
            if s.accepted > 4 * rounds || !block.continues(self.position, token) {
                return None;
            }
            s.transitions.propose(&s.history, block)
        });
        let source = if lookup.is_some() {
            Source::Lookup
        } else {
            Source::Solospec
        };
        let tree = if let Some(tree) = lookup {
            s.lookup_hits += 1;
            // Normally draft_solo synchronizes before verify_solo reuses paths.
            self.stream.synchronize().map_err(cuda)?;
            tree
        } else {
            let ids = match &previous {
                Some(b) => b.draft_ids(self.position, token),
                None => {
                    let mut ids = [MASK; BLOCK];
                    ids[0] = token;
                    ids
                }
            };
            self.draft_solo(&ids)?
        };
        self.tap.publish(|| tree.proposal(source));
        self.verify_solo(tree, remaining)?;
        self.position += 1;
        self.valid = true;
        Ok(self.solo.as_ref().unwrap().block.as_ref().unwrap().winners[0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solo_kv_padding_respects_model_limit_and_preserves_invalid_inputs() {
        assert_eq!(kv_capacity(1, 128), BLOCK);
        assert_eq!(kv_capacity(64, 128), 95);
        assert_eq!(kv_capacity(127, 128), 128);
        assert_eq!(kv_capacity(128, 128), 128);
        // The memory planner must still reject zero and oversized requests.
        assert_eq!(kv_capacity(0, 128), 0);
        assert_eq!(kv_capacity(129, 128), 129);
    }

    #[test]
    fn solo_lookup_requires_a_matching_suffix_and_handles_overlap() {
        let mut history: Vec<u32> = (0..80).collect();
        assert!(Tree::lookup(&history).is_none());
        history.extend(8..23);
        assert!(Tree::lookup(&history).is_none());
        history.push(23);
        let copy = Tree::lookup(&history).unwrap();
        assert_eq!(copy.tokens, (23..55).collect::<Vec<_>>());
        assert_eq!(copy.paths[31][0], 31);
        assert_eq!(
            copy.paths[31][1..],
            std::array::from_fn::<_, BLOCK, _>(|i| i as u32)
        );
        *history.last_mut().unwrap() = 99;
        assert!(Tree::lookup(&history).is_none());

        let repeat: Vec<_> = (1..=3).cycle().take(21).collect();
        let tree = Tree::lookup(&repeat).unwrap();
        assert_eq!(
            tree.tokens,
            [3, 1, 2]
                .into_iter()
                .cycle()
                .take(BLOCK)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn solo_recurrence_keeps_each_parent_live_in_five_slots() {
        // A chain, a fan, a full binary tree and two interleaved chains.
        for shape in 0..4 {
            let mut tree = Tree::new(0);
            let mut parents = [None; BLOCK];
            for (i, parent) in parents.iter_mut().enumerate().skip(1) {
                let p = match shape {
                    0 => i - 1,
                    1 => 0,
                    2 => (i - 1) / 2,
                    _ => i.saturating_sub(2),
                };
                *parent = Some(p);
                tree.push(p, i as u32);
            }
            let mut slots = [None; 5];
            let mut visited = [false; BLOCK];
            for step in tree.recurrence_order() {
                let [node, src, dst, _] = step.to_le_bytes().map(usize::from);
                assert!(!visited[node]);
                if node == 0 {
                    assert_eq!(src, 0);
                }
                assert_eq!(slots[src], parents[node]);
                slots[dst] = Some(node);
                visited[node] = true;
            }
            assert!(visited.into_iter().all(|v| v));
        }
    }

    #[test]
    fn solo_xray_proposal_keeps_the_tree() {
        let mut tree = Tree::new(9);
        tree.push(0, 1);
        tree.push(0, 2);
        tree.push(2, 3);
        tree.push(3, 4);
        assert_eq!(
            tree.proposal(Source::Solospec),
            Proposal {
                ids: vec![9, 1, 2, 3, 4],
                parents: vec![0, 0, 0, 2, 3],
                sources: vec![Source::Solospec; 5],
            }
        );
    }

    #[test]
    fn solo_draft_hints_align_to_unconsumed_positions() {
        let tokens: Vec<_> = (10..630).collect();
        let mut block = Verified {
            start: 16384,
            tree: Tree::build(9, &tokens, &vec![-1.; 31 * 21 * 20]).unwrap(),
            winners: std::array::from_fn(|i| 20 + i as u32),
            path: vec![0, 2],
        };
        // Nodes 1..=20 are siblings. Node 21 is the first at depth two;
        // its winner predicts the third token. No node reached depth three.
        let ids = block.draft_ids(16386, 22);
        assert_eq!(&ids[..3], &[22, 41, 70]);
        assert_eq!(ids[16], 350);
        assert_eq!(ids[17..], [MASK; BLOCK - 17]);
        // A forced token or interrupted path starts with fresh masks.
        assert_eq!(block.draft_ids(16386, 99)[1..], [MASK; BLOCK - 1]);
        assert_eq!(block.draft_ids(16385, 20)[1..], [MASK; BLOCK - 1]);
        block.path = (0..30).collect();
        assert_eq!(&block.draft_ids(16414, 49)[..3], &[49, 610, MASK]);
        block.path.extend([30, 31]);
        assert_eq!(block.draft_ids(16416, 51)[1..], [MASK; BLOCK - 1]);
        // A lookup-only tree has no adapter predictions to reuse.
        block.tree = Tree::lookup(&[42; 33]).unwrap();
        block.path = vec![0];
        assert_eq!(block.draft_ids(16385, 20)[1..], [MASK; BLOCK - 1]);
    }

    #[test]
    fn solo_best_first_expands_siblings_and_breaks_ties_by_rank() {
        let ids: Vec<_> = (10..630).collect();
        let mut scores = vec![-100.; 31 * 21 * 20];
        scores[400..402].fill(-0.7);
        scores[420 + 3] = -0.5;
        scores[440 + 4] = -0.1;
        let tree = Tree::build(9, &ids, &scores).unwrap();
        assert_eq!(&tree.tokens[..5], &[9, 10, 11, 34, 33]);
        assert_eq!(&tree.paths[3][..4], &[2, 0, 2, 3]);
        assert_eq!(&tree.paths[4][..4], &[2, 0, 1, 4]);
        scores[400] = f32::NAN;
        assert!(Tree::build(9, &ids, &scores).is_err());
    }

    #[test]
    fn solo_transition_tree_backs_off_to_the_overlapping_position() {
        let mut transitions = Transitions::default();
        let mut tree = Tree::new(1);
        for token in 2..=BLOCK as u32 {
            tree.push(0, token);
        }
        let mut top = [[MASK; TOP_WORDS]; BLOCK];
        for row in &mut top {
            row[0] = 3;
            row[K] = 0f32.to_bits();
        }
        // Token 90 won, but was never verified as an input. Candidate 2
        // predicts 77, while the rest of the overlapping rows predict 3.
        top[0][0] = 90;
        top[0][1] = 2;
        top[1][0] = 77;
        transitions.record(&tree.tokens, top.as_flattened(), 100);
        let block = Verified {
            start: 5,
            tree,
            winners: [90; BLOCK],
            path: vec![0],
        };
        let history = [40, 40, 41, 42, 43, 1, 90];
        let proposed = transitions.propose(&history, &block).unwrap();
        assert_eq!(&proposed.tokens[..2], &[90, 3]);
        assert!(proposed.tokens.contains(&77));
        assert!(!proposed.tokens.contains(&40));
        transitions.clear();
        assert!(transitions.propose(&history, &block).is_none());
        // A single reachable edge (90 -> 77) cannot fill the verifier.
        // Discard the partial tree so the adapter can draft instead.
        transitions.record(&[90], &top[1], 100);
        assert!(transitions.propose(&history, &block).is_none());
    }

    #[test]
    fn solo_transition_tree_weights_recent_rows_and_bounds_fanout() {
        let mut transitions = Transitions::default();
        let mut top = [[0u32; TOP_WORDS]; BLOCK];
        for (i, row) in top.iter_mut().enumerate() {
            for rank in 0..K {
                row[rank] = (K * i + rank) as u32;
                row[K + rank] = (-(rank as f32)).to_bits();
            }
        }
        let block = Verified {
            start: 0,
            tree: Tree::new(1),
            winners: [1; BLOCK],
            path: vec![0],
        };
        transitions.record(&[1; BLOCK], top.as_flattened(), 10000);
        let history: Vec<_> = (1000..3000).flat_map(|x| [x, 1]).collect();
        let tree = transitions.propose(&history, &block).unwrap();
        assert_eq!(tree.tokens[1], ((BLOCK - 1) * K) as u32);
        assert_eq!(tree.tokens.len(), BLOCK);
        for node in 1..BLOCK {
            assert_eq!(tree.paths[node][0], 1);
            assert!(tree.tokens[node] >= ((BLOCK - 4) * K) as u32);
            assert!(!tree.tokens[..node].contains(&tree.tokens[node]));
        }
    }

    #[test]
    fn solo_transition_tree_requires_a_continuation_and_rechecks_every_edge() {
        let mut tree = Tree::new(1);
        for token in 2..=BLOCK as u32 {
            tree.push(0, token);
        }
        let block = Verified {
            start: 10,
            tree,
            winners: [2; BLOCK],
            path: vec![0],
        };
        assert!(block.continues(11, 2));
        assert!(!block.continues(10, 2));
        assert!(!block.continues(11, 3));
        let mut transitions = Transitions::default();
        assert!(transitions.propose(&[1, 2], &block).is_none());
        let mut top = [[0u32; TOP_WORDS]; BLOCK];
        for row in &mut top {
            for rank in 0..K {
                row[rank] = rank as u32 + 3;
                row[K + rank] = (-(rank as f32)).to_bits();
            }
        }
        // The root row's most likely token is padding. The first valid
        // candidate must be used instead, even on an off-path row.
        top[1][0] = 100;
        transitions.record(&block.tree.tokens, top.as_flattened(), 100);
        let proposed = transitions.propose(&[1, 2], &block).unwrap();
        assert_eq!(&proposed.tokens[..2], &[2, 4]);
        assert_eq!(proposed.predictions, [MASK; BLOCK - 1]);
        assert_eq!(proposed.tokens.len(), BLOCK);
        for (i, path) in proposed.paths.iter().enumerate().skip(1) {
            assert!(proposed.tokens[i] < 100);
            assert!((path[path[0] as usize] as usize) < i);
        }
        transitions.clear();
        assert!(transitions.propose(&[2, 3], &block).is_none());
    }

    #[test]
    fn solo_rejects_mismatched_checkpoint() {
        assert!(check_hash("adapter", &[1, 2, 3], ADAPTER_HASH).is_err());
    }

    fn check_draft_distribution(e: &mut Qwen35Engine) {
        let embed = e.ptr(e.weights.embed);
        let s = e.solo.as_mut().unwrap();
        // The first row includes a padded LM-head ID. The second isolates
        // a tail too small to survive adding log(sum) to the row maximum.
        unsafe {
            let logits = s.scores.as_host_slice_mut::<f32>();
            for row in logits.as_chunks_mut::<VOCAB>().0 {
                row.fill(-50.);
                row[MASK as usize] = 100.;
                row[0] = 80.;
                row[4096] = 67.25;
            }
            logits[VOCAB - 1] = 80.;
            e.kernels
                .solo_scores(
                    &e.stream,
                    &s.dense,
                    s.projections,
                    s.head,
                    embed,
                    embed,
                    s.scores.as_device_ptr(),
                    0,
                    s.work.as_device_ptr(),
                    s.top.as_device_ptr(),
                    s.lattice.as_device_ptr(),
                )
                .unwrap();
        }
        e.stream.synchronize().unwrap();
        let top = unsafe { s.top.as_host_slice::<u32>() };
        let lp = f32::from_bits(top[K]);
        let sharp = f32::from_bits(top[TOP_WORDS + K]);
        assert!(
            (lp + std::f32::consts::LN_2).abs() < 2e-6
                && (sharp + (-12.75f32).exp().ln_1p()).abs() < 1e-7,
            "padded row log p={lp}, concentrated row log p={sharp}"
        );
        assert_eq!(&top[..2], &[0, VOCAB as u32 - 1]);
        // Verification needs one additional row and must not overwrite
        // either the draft top rows or the full target logits.
        unsafe {
            s.scores.as_host_slice_mut::<f32>()[31 * VOCAB + 77] = 90.;
            e.kernels
                .solo_verify_top(
                    &e.stream,
                    s.scores.as_device_ptr(),
                    s.work.as_device_ptr(),
                    s.lattice.as_device_ptr(),
                )
                .unwrap();
        }
        e.stream.synchronize().unwrap();
        let verified = unsafe { s.lattice.as_host_slice::<u32>() };
        assert_eq!(&verified[..31 * TOP_WORDS], top);
        assert_eq!(verified[31 * TOP_WORDS], 77);
        assert_eq!(
            unsafe { s.scores.as_host_slice::<f32>() }[31 * VOCAB + 77],
            90.
        );
    }

    fn check_lora_projection(e: &Qwen35Engine) {
        let s = e.solo.as_ref().unwrap();
        // Use a contiguous slice of real BF16 embeddings as a 32x6144 input.
        let x = e.ptr(e.weights.embed);
        let bytes = BLOCK * 128 * 2;
        let reference = DeviceBuffer::alloc(bytes).unwrap();
        let branch = DeviceBuffer::alloc(BLOCK * HIDDEN * 2).unwrap();
        let (dst, branch_ptr) = (reference.as_device_ptr(), branch.as_device_ptr());
        let temp = s.work.as_device_ptr();
        s.dense
            .linear_bf16_batched(&e.stream, x, s.lora[0][0], 32, 6144, 128, dst)
            .unwrap();
        e.stream.synchronize().unwrap();
        let mut expected = vec![0; bytes];
        let mut got = vec![0; bytes];
        copy_from_device_sync(&mut expected, dst).unwrap();
        // The API also accepts 4-byte alignment. Exercise mixed async
        // and scalar copies within each tile using the same input bytes.
        let shifted = DeviceBuffer::alloc(BLOCK * 6144 * 2 + 4).unwrap();
        let offset = shifted.as_device_ptr() + 4;
        copy_device_async(offset, x, BLOCK * 6144 * 2, &e.stream).unwrap();
        for input in [x, offset] {
            copy_to_device_sync(branch_ptr, &vec![0; BLOCK * HIDDEN * 2]).unwrap();
            copy_to_device_sync(temp, &vec![0xff; bytes]).unwrap();
            unsafe {
                e.kernels
                    .solo_lora(&e.stream, &s.dense, input, s.lora[0], branch_ptr, temp)
                    .unwrap();
            }
            e.stream.synchronize().unwrap();
            copy_from_device_sync(&mut got, temp).unwrap();
            assert_eq!(got.iter().zip(&expected).position(|(a, b)| a != b), None);
        }
    }

    fn check_consecutive_drafts(e: &mut Qwen35Engine) {
        // Compare the second adapter call with an explicit draft at the
        // same prefix. Greedy output alone cannot detect missing hints.
        let prompt = [
            8556, 2542, 625, 39507, 51532, 25, 43112, 72, 18, 17, 2387, 1411, 585, 18, 17, 313,
            198, 262, 11604, 18879, 363,
        ];
        for interrupt in [false, true] {
            e.reset_caches().unwrap();
            let root = e.prefill(&prompt).unwrap();
            let mut next = e.greedy_step(root, 64).unwrap();
            let first = e.solo.as_ref().unwrap().block.as_ref().unwrap();
            let n = first.path.len();
            assert!((2..BLOCK - 1).contains(&n));
            let mut ids = [MASK; BLOCK];
            if interrupt {
                next = (next + 1) % 10000;
            } else {
                let hints = &first.tree.predictions[n..];
                let count = hints.len().min(16);
                ids[1..=count].copy_from_slice(&hints[..count]);
                for (offset, id) in ids[1..=count].iter_mut().enumerate() {
                    if let Some(node) = first
                        .tree
                        .paths
                        .iter()
                        .position(|p| p[0] as usize == n + offset)
                    {
                        *id = first.winners[node];
                    }
                }
                for i in 1..n {
                    next = e.greedy_step(next, 64 - i).unwrap();
                }
            }
            ids[0] = next;
            let history = e.solo.as_ref().unwrap().history.clone();
            e.greedy_step(next, BLOCK).unwrap();
            assert_eq!(e.solospec_trees(), Some(2));
            assert_eq!(e.solospec_lookup_hits(), 0);
            let second = e.solo.as_ref().unwrap().block.as_ref().unwrap();
            let actual = second.tree.predictions;
            e.reset_caches().unwrap();
            e.prefill(&history).unwrap();
            assert_eq!(actual, e.draft_solo(&ids).unwrap().predictions);
        }
    }

    fn check_consecutive_lookups(e: &mut Qwen35Engine) {
        // The repeated prose/Rust cycle from the drafter sweep. Accept a full
        // chain, start a second lookup, then commit a partial chain to decode.
        let cycle = [
            5836, 279, 10849, 11, 279, 2545, 13159, 4661, 279, 6522, 8556, 2542, 625, 39507, 51532,
            25, 43112, 72, 18, 17, 2387, 1411, 585, 18, 17, 313, 198, 262, 11604, 18879, 363,
        ];
        let prompt: Vec<_> = cycle.into_iter().cycle().take(1024).collect();
        e.reset_caches().unwrap();
        let mut token = e.prefill(&prompt).unwrap();
        let mut expected = Vec::new();
        for _ in 0..BLOCK + 4 {
            token = e.decode_step(token).unwrap();
            expected.push((token, e.logits().to_vec()));
        }
        e.reset_caches().unwrap();
        token = e.prefill(&prompt).unwrap();
        for (i, (winner, logits)) in expected.into_iter().enumerate() {
            token = if i == BLOCK + 3 {
                e.decode_step(token).unwrap()
            } else {
                e.greedy_step(token, BLOCK + 4 - i).unwrap()
            };
            assert_eq!(token, winner);
            assert_eq!(e.logits(), logits);
            if i == 0 || i == BLOCK {
                let block = e.solo.as_ref().unwrap().block.as_ref().unwrap();
                assert_eq!(block.tree.paths[BLOCK - 1][0], (BLOCK - 1) as u32);
            }
        }
        assert_eq!(e.solospec_trees(), Some(2));
    }

    fn check_lookup_commit_and_reuse(e: &mut Qwen35Engine) {
        // A forced root completes a 16-token match with less than one tree
        // of free space. Diverge from its only branch on the very next row.
        let prompt: Vec<u32> = (0..(e.capacity - 19) as u32).chain(0..15).collect();
        e.reset_caches().unwrap();
        e.prefill(&prompt).unwrap();
        let first = e.decode_step(15).unwrap();
        let first_logits = e.logits().to_vec();
        let second = e.decode_step(99).unwrap();
        let second_logits = e.logits().to_vec();

        e.configure_prefix_cache(Some(1)).unwrap();
        assert_eq!(e.begin_request(&prompt, true).unwrap(), 0);
        e.prefill(&prompt).unwrap();
        e.checkpoint().unwrap();
        assert_eq!(e.greedy_step(15, 4).unwrap(), first);
        assert_eq!(e.logits(), first_logits);
        assert_eq!(e.solospec_trees(), Some(1));
        let block = e.solo.as_ref().unwrap().block.as_ref().unwrap();
        assert_eq!(block.tree.tokens, (15..47).collect::<Vec<_>>());
        assert_eq!(e.greedy_step(99, 3).unwrap(), second);
        assert_eq!(e.logits(), second_logits);
        assert_eq!(e.solospec_trees(), Some(2));
        e.finish_request(&prompt, &[15, 99, second]).unwrap();
        let mut next = prompt.clone();
        next.extend([15, 99, second]);
        let live = e.begin_request(&next, true).unwrap();
        assert_eq!(live, prompt.len() + 2);
        assert_eq!(e.solo.as_ref().unwrap().history, next[..live]);
        e.prefill(&next[live..]).unwrap();
        e.finish_request(&next, &[]).unwrap();
        assert_eq!(e.begin_request(&prompt, true).unwrap(), prompt.len());
        assert_eq!(e.solo.as_ref().unwrap().history, prompt);
        assert_eq!(e.greedy_step(15, 4).unwrap(), first);
        assert_eq!(e.logits(), first_logits);
        e.greedy_step(99, 3).unwrap();
        e.greedy_step(42, 2).unwrap();
        e.greedy_step(77, 1).unwrap();
        assert_eq!(e.remaining_output_tokens(), 0);
        assert!(e.greedy_step(0, 1).is_err());
    }

    #[test]
    #[ignore = "requires GB10 and pinned Qwen and SoloSpec checkpoints"]
    fn solo_long_interrupted_reuse() {
        let dir = std::env::var("BARE_QWEN35_MODEL").unwrap();
        let pair = std::env::var("BARE_QWEN35_SOLOSPEC").unwrap();
        let ctx = CudaContext::primary(&bare_cuda::CudaDevice::get(0).unwrap()).unwrap();
        let mut e = Qwen35Engine::load_with_solospec(
            Path::new(&dir),
            ctx,
            &MemoryGuard::new(Default::default()),
            65600,
            Path::new(&pair),
        )
        .unwrap();
        e.configure_prefix_cache(Some(1)).unwrap();
        let short = e.prefill(&[42]).unwrap();
        let expected = e.greedy_step(short, 4).unwrap();
        let prompt: Vec<u32> = (0..65535).collect();
        assert_eq!(e.begin_request(&prompt, false).unwrap(), 0);
        let root = e.prefill(&prompt).unwrap();
        e.checkpoint().unwrap();
        let first = e.decode_step(root).unwrap();
        let logits = e.logits().to_vec();
        let forced = (first + 1) % 10000;
        let second = e.decode_step(forced).unwrap();
        let second_logits = e.logits().to_vec();
        let next = e.decode_step(77).unwrap();
        let next_logits = e.logits().to_vec();
        e.finish_request(&prompt, &[root, forced, 77, next])
            .unwrap();

        // Force a disagreement at the crossing, then cancel the second
        // tree after its root. Only those two inputs may become live.
        assert_eq!(e.begin_request(&prompt, true).unwrap(), prompt.len());
        assert_eq!(e.greedy_step(root, 8).unwrap(), first);
        assert_eq!(e.logits(), logits);
        assert_eq!(e.solospec_trees(), Some(1));
        assert_eq!(e.solospec_lookup_hits(), 0);
        assert_eq!(e.greedy_step(forced, 7).unwrap(), second);
        assert_eq!(e.logits(), second_logits);
        e.finish_request(&prompt, &[root, forced, second]).unwrap();
        let mut tool = prompt.clone();
        tool.extend([root, forced, 77]);
        let reuse = e.begin_request(&tool, false).unwrap();
        assert_eq!(reuse, prompt.len() + 2);
        assert_eq!(e.solo.as_ref().unwrap().history, tool[..reuse]);
        assert!(!e.solo_active);
        assert_eq!(e.prefill(&tool[reuse..]).unwrap(), next);
        assert_eq!(e.logits(), next_logits);
        e.finish_request(&tool, &[]).unwrap();

        assert_eq!(e.begin_request(&prompt, true).unwrap(), prompt.len());
        assert!(e.solo_active);
        assert_eq!(e.solo.as_ref().unwrap().history, prompt);
        // Simulate the model limit by making the allocated padding usable.
        e.capacity = e.kv_capacity;
        e.prefill(&[42; 65]).unwrap();
        assert_eq!(e.remaining_output_tokens(), 31);
        e.greedy_step(91, 31).unwrap();
        assert_eq!(e.solospec_counts(), (0, 0));
        e.reset_caches().unwrap();
        assert_eq!(e.prefill(&[42]).unwrap(), short);
        assert_eq!(e.greedy_step(short, 4).unwrap(), expected);
    }

    #[test]
    #[ignore = "requires GB10 and pinned Qwen and SoloSpec checkpoints"]
    fn solo_tree_logits_commit_reset_and_budget() {
        let dir = std::env::var("BARE_QWEN35_MODEL").unwrap();
        let pair = std::env::var("BARE_QWEN35_SOLOSPEC").unwrap();
        let ctx = CudaContext::primary(&bare_cuda::CudaDevice::get(0).unwrap()).unwrap();
        let mut e = Qwen35Engine::load_with_solospec(
            Path::new(&dir),
            ctx,
            &MemoryGuard::new(Default::default()),
            1344,
            Path::new(&pair),
        )
        .unwrap();
        check_lora_projection(&e);
        check_draft_distribution(&mut e);
        // Include a mixed cached/tree stripe and a tree spanning two
        // different attention split widths on the grouped draft path.
        for n in [13, 253, 257, 1053, 1277] {
            let prompt = vec![42; n];
            e.reset_caches().unwrap();
            e.prepare_generation(false);
            let mut ids = vec![e.prefill(&prompt).unwrap()];
            let mut logits = Vec::new();
            for _ in 0..10 {
                ids.push(e.greedy_step(*ids.last().unwrap(), 10).unwrap());
                logits.push(e.logits().to_vec());
            }
            assert_eq!(e.solospec_counts(), (0, 0));
            if n == 13 {
                // With only 16 tokens at the next root, a preceding 16-token
                // match is impossible even if the model keeps repeating 42.
                // Place the next root on a rejected branch. Its distribution
                // can suggest a tree, but even its first logit must be recomputed.
                e.reset_caches().unwrap();
                e.prefill(&prompt).unwrap();
                let mut tree = Tree::new(ids[0]);
                tree.push(0, ids[1]);
                tree.push(1, (ids[2] + 1) % 10000);
                tree.push(2, ids[2]);
                for parent in 3..BLOCK - 1 {
                    tree.push(parent, 77);
                }
                e.verify_solo(tree, 10).unwrap();
                for i in 0..3 {
                    assert_eq!(e.greedy_step(ids[i], 10 - i).unwrap(), ids[i + 1]);
                    assert_eq!(e.logits(), logits[i]);
                }
                assert_eq!(e.solospec_trees(), Some(2));
                assert_eq!(e.solospec_lookup_hits(), 1);
                assert!(Tree::lookup(&e.solo.as_ref().unwrap().history).is_none());
                // Interrupt that proposal after the root, committing only it.
                assert_eq!(e.decode_step(ids[3]).unwrap(), ids[4]);
                assert_eq!(e.logits(), logits[3]);
            }
            e.reset_caches().unwrap();
            assert_eq!(e.prefill(&prompt).unwrap(), ids[0]);
            // Force a non-contiguous path through siblings, then interrupt it.
            let mut tree = Tree::new(ids[0]);
            for i in 1usize..32 {
                let depth = i.div_ceil(2);
                tree.push(
                    i.saturating_sub(2),
                    if i % 2 == 0 { ids[depth.min(9)] } else { 77 },
                );
            }
            e.verify_solo(tree, 9).unwrap();
            let cached = e.solo.as_ref().unwrap().block.as_ref().unwrap();
            assert_eq!(&cached.path[..5], &[0, 2, 4, 6, 8]);
            for i in 0..5 {
                assert_eq!(e.greedy_step(ids[i], 9 - i).unwrap(), ids[i + 1]);
                assert_eq!(e.logits(), logits[i]);
            }
            assert_eq!(e.decode_step(ids[5]).unwrap(), ids[6]);
            assert_eq!(e.logits(), logits[5]);
            let mut consumed = prompt.clone();
            consumed.extend_from_slice(&ids[..6]);
            assert_eq!(e.solo.as_ref().unwrap().history, consumed);
            e.reset_caches().unwrap();
            assert!(e.solo.as_ref().unwrap().history.is_empty());
            let mut token = e.prefill(&prompt).unwrap();
            for i in 0..10 {
                token = e.greedy_step(token, 10 - i).unwrap();
                if n == 13 && i == 0 {
                    // First eight edges from NVIDIA's Triton scorer and
                    // build_tree on this prompt's draft inputs (f8fde52).
                    let tree = &e.solo.as_ref().unwrap().block.as_ref().unwrap().tree;
                    let edges: Vec<_> = (1..=8)
                        .map(|child| {
                            let p = tree.paths[child];
                            (p[p[0] as usize], tree.tokens[child])
                        })
                        .collect();
                    assert_eq!(
                        edges,
                        [
                            (0, 48758),
                            (1, 42),
                            (0, 42),
                            (2, 48758),
                            (3, 48758),
                            (2, 198),
                            (2, 42),
                            (1, 198)
                        ]
                    );
                }
                assert_eq!(token, ids[i + 1]);
                assert_eq!(e.logits(), logits[i]);
            }
            assert!(e.solospec_counts().0 > 0);
        }
        let prompt = [
            248045, 846, 198, 657, 799, 11247, 303, 279, 12570, 1785, 13, 248046, 198, 248045,
            74455, 198, 248068, 271, 248069, 271,
        ];
        for (limit, expected) in [(1, &[44][..]), (8, &[44, 1506, 248046])] {
            e.reset_caches().unwrap();
            let out =
                crate::generate_stream(&mut e, &prompt, limit, &Default::default(), &mut |_| true)
                    .unwrap();
            assert_eq!(out.token_ids, expected);
            assert_eq!(e.pos(), prompt.len() + expected.len() - 1);
            assert_eq!(e.solospec_counts().0 == 0, limit == 1);
        }
        check_consecutive_drafts(&mut e);
        check_consecutive_lookups(&mut e);
        check_lookup_commit_and_reuse(&mut e);
    }
}
