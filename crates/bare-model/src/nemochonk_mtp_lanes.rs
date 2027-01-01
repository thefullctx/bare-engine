//! The MTP drafter for several sequences.
//!
//! Weights and activations exist once. What belongs to a sequence is small: the attention cache,
//! the hidden state that the next pair needs, and how much of the sequence was seen. An
//! [`MtpLane`] is that for a sequence that the drafter is not working on, and
//! [`SequenceSwap::swap_sequence`] exchanges it with the current one on the host, without touching
//! the device. Captured graphs hold the addresses of a cache, so they move along.

use bare_runtime::vmm_budget::VmmBudgetTracker;

use super::*;
use crate::nemochonk_engine::SequenceSwap;

/// The state of one sequence of a [`NemoChonkMtpDrafter`].
pub(crate) struct MtpLane {
    // Graphs drop before the memory they use.
    graphs: Vec<[GraphSlot; 2]>,
    graph_head: DraftHeadKey,
    sampled_graphs: Vec<[GraphSlot; 2]>,
    sampled_graph_head: DraftHeadKey,
    step_graphs: [[GraphSlot; 2]; 2],
    step_graph_head: DraftHeadKey,
    /// Takes no memory until the sequence has rows, if caches are paged.
    planes: CachePlanes,
    /// Holds `carry` and `argmax_scratch`.
    state: Arena,
    caches: Vec<[u64; 2]>,
    carry: u64,
    argmax_scratch: u64,
    seen: usize,
    pos: usize,
    broken: bool,
}

/// What a sequence keeps besides its cache: the addresses of its carry and argmax scratch.
fn lane_state(dry: bool, dim: usize) -> Result<(Arena, u64, u64), String> {
    let mut state = Arena::new(dry);
    let carry = state.alloc(dim * 2)?;
    let argmax_scratch = state.alloc(ARGMAX_SCRATCH_BYTES)?;
    Ok((state, carry, argmax_scratch))
}

/// Device memory of one more sequence of up to `max_seq_len` tokens, before it has any.
fn lane_bytes(c: &Config, max_seq_len: usize, paged: bool) -> Result<u64, String> {
    let cache: usize = if paged {
        0
    } else {
        plane_bytes(c.cache_row_bytes(), 1, max_seq_len)
            .iter()
            .sum()
    };
    Ok(lane_state(true, c.dim)?.0.bytes + cache as u64)
}

impl SequenceSwap for NemoChonkMtpDrafter {
    type Sequence = MtpLane;

    fn sequence_bytes(model_dir: &Path, max_seq_len: usize, paged: bool) -> Result<u64, String> {
        let (cfg, _) = Config::parse_mtp(&read_json(&model_dir.join("params.json"))?)?;
        lane_bytes(&cfg, max_seq_len, paged)
    }

    fn new_sequence(&self, tracker: Option<Arc<VmmBudgetTracker>>) -> Result<MtpLane, String> {
        self.ctx.set_current().map_err(cuda)?;
        let l = &self.net.layers;
        let (mut state, carry, argmax_scratch) = lane_state(false, l.cfg.dim)?;
        state.zero(&l.stream)?;
        l.stream.synchronize().map_err(cuda)?;
        let planes = plane_bytes(l.cfg.cache_row_bytes(), 1, self.max_seq_len);
        let planes = CachePlanes::new(planes, tracker)?;
        Ok(MtpLane {
            graphs: empty_graphs(),
            graph_head: DraftHeadKey::Full,
            sampled_graphs: empty_graphs(),
            sampled_graph_head: DraftHeadKey::Full,
            step_graphs: empty_step_graphs(),
            step_graph_head: DraftHeadKey::Full,
            caches: planes.ptrs().as_chunks().0.to_vec(),
            planes,
            state,
            carry,
            argmax_scratch,
            seen: 0,
            pos: 0,
            broken: false,
        })
    }

    fn swap_sequence(&mut self, lane: &mut MtpLane) {
        use std::mem::swap;
        swap(&mut self.graphs, &mut lane.graphs);
        swap(&mut self.graph_head, &mut lane.graph_head);
        swap(&mut self.sampled_graphs, &mut lane.sampled_graphs);
        swap(&mut self.sampled_graph_head, &mut lane.sampled_graph_head);
        swap(&mut self.step_graphs, &mut lane.step_graphs);
        swap(&mut self.step_graph_head, &mut lane.step_graph_head);
        swap(&mut self.planes, &mut lane.planes);
        swap(&mut self.state, &mut lane.state);
        swap(&mut self.net.layers.caches, &mut lane.caches);
        swap(&mut self.net.io.carry, &mut lane.carry);
        swap(&mut self.net.io.argmax_scratch, &mut lane.argmax_scratch);
        swap(&mut self.seen, &mut lane.seen);
        swap(&mut self.pos, &mut lane.pos);
        swap(&mut self.broken, &mut lane.broken);
    }

    fn sequence_stats(lane: &MtpLane) -> VmmSlabStats {
        lane.planes.stats()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk_cuda::tests::full_params;
    use serde_json::json;

    /// Another sequence costs its carry until it has tokens, and then 1156 bytes for each.
    #[test]
    fn nemochonk_mtp_lanes_take_memory_by_the_token() {
        let mut params = full_params();
        params["mtp"] = json!({
            "n_layers": 1, "depth": 3, "norm_strategy": "megatron", "is_moe": true,
            "shortcut_moe": true,
            "dsa": { "topk": 512, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-6,
                     "fp8_indexer": true, "fp8_kv_cache": false }
        });
        let (c, _) = Config::parse_mtp(&params).unwrap();
        let fixed = lane_bytes(&c, 32_768, true).unwrap();
        // The last hidden state and the argmax scratch.
        assert_eq!(fixed, 3072 * 2 + 16);
        assert_eq!(lane_bytes(&c, 262_144, true).unwrap(), fixed);
        for tokens in [1, 32_768, 262_144] {
            let eager = lane_bytes(&c, tokens, false).unwrap();
            assert_eq!(eager - fixed, 1156 * tokens as u64);
        }
    }
}
