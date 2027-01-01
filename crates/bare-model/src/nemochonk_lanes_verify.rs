//! One verify pass over the drafts of several lanes.
//!
//! [`NemoChonkCudaEngine::run_lanes`] feeds one token to each lane. This feeds a *block* of them,
//! the anchor and the drafts of that lane, and reads the weights once for all blocks:
//!
//! ```text
//! rows      0  1  2  3 | 4  5  6 | 7          lanes 0, 2, 3 with 3, 2 and 0 drafts
//! weights   ------------ once ------------
//! state     lane 0     | lane 2  | lane 3     each from its own position on
//! ```
//!
//! Everything without sequence state runs over all rows, and on up to [`EXACT_VERIFY_ROWS`] of
//! them no row depends on the others. So each lane gets the bits of decoding it alone, as in a
//! verify pass of its own. The recurrent state from before each row goes to the same snapshots
//! that single-lane verify passes use, each block at its own rows, and
//! [`NemoChonkCudaEngine::commit_lane_rows`] takes a lane back to any of them.
//!
//! The logits come from the readout of [`Net::forward_with`], so a change of the target's LM head
//! there holds here too.

use bare_cuda::nemochonk_kernels as nk;

use super::*;

/// The rows of one lane in a shared verify pass.
pub(crate) struct LaneBlock<'a> {
    state: &'a LanePtrs,
    /// Its first row in the pass, and how many there are.
    first: usize,
    rows: usize,
    /// Tokens of the lane before the pass.
    pos: usize,
    /// Bound on the positions that the rows see.
    pub(crate) keys: usize,
    /// Whether some row sees more than `topk` positions.
    pub(crate) sparse: bool,
}

/// Address of the snapshot of `row`, of `bytes` each.
fn snap_at(base: u64, row: usize, bytes: usize) -> u64 {
    base + (row * bytes) as u64
}

/// Which snapshot a lane goes back to after it consumed `consumed` of its `rows` rows, the first
/// of which is `first`. `None` if its live state is right: it consumed all of them.
fn kept_snapshot(first: usize, rows: usize, consumed: usize) -> Option<usize> {
    (consumed < rows).then_some(first + consumed)
}

/// Whether blocks of `(first, rows)` cover `total` rows in order, without a gap.
fn blocks_are_packed(blocks: impl IntoIterator<Item = (usize, usize)>, total: usize) -> bool {
    let mut end = 0;
    for (first, rows) in blocks {
        if first != end || rows == 0 {
            return false;
        }
        end += rows;
    }
    end == total
}

impl CudaLane {
    /// [`NemoChonkCudaEngine::has_prediction`] of a lane that is swapped out.
    pub(crate) fn has_prediction(&self) -> bool {
        self.predicted
    }
}

impl Net {
    /// Enqueues the rows of `blocks`, `total` in all, whose tokens start the token buffer. Leaves
    /// the hidden state, logits and argmax of each where a verify pass does. Depends only on its
    /// arguments, so it can be captured.
    fn forward_lane_blocks(&self, blocks: &[LaneBlock<'_>], total: usize, capture: bool) -> Launch {
        let (l, g) = (&self.layers, self.layers.cfg.gdp);
        let (conv_bytes, state_bytes) = (conv_state_bytes(g), recurrent_state_bytes(g));
        let pass = |rows, pos, keys, sparse| Pass {
            rows,
            pos,
            keys,
            sparse,
            readout: Readout::Verify,
        };
        let mut gdp_layer = 0;
        self.forward_with(pass(total, 0, 0, false), |mixer| match mixer {
            Mixer::Gdp(gdp) => {
                l.gdp_project(gdp, total)?;
                for b in blocks {
                    // A lane always consumes its anchor, so a single row is never taken back.
                    let snaps = match b.rows {
                        1 => [0, 0],
                        _ => [
                            snap_at(gdp.conv_snap, b.first, conv_bytes),
                            snap_at(gdp.state_snap, b.first, state_bytes),
                        ],
                    };
                    l.gdp_advance(gdp, b.first, b.rows, b.state.gdp[gdp_layer], snaps)?;
                }
                gdp_layer += 1;
                l.gdp_finish(gdp, total)
            }
            Mixer::Dsa(dsa) => {
                l.dsa_project(dsa, total)?;
                for b in blocks {
                    let keys = if capture { b.keys } else { b.pos + b.rows };
                    let pass = pass(b.rows, b.state.pos, keys, b.sparse);
                    l.dsa_attend(dsa, b.first, pass, b.state.caches[dsa.cache])?;
                }
                l.dsa_finish(dsa, total)
            }
        })
    }
}

impl NemoChonkCudaEngine {
    /// Most rows of a [`Self::run_lanes_verify`]: what was allocated at load, as far as it gives
    /// every lane the bits of decoding it alone.
    pub(crate) fn lanes_verify_rows(&self) -> usize {
        self.verify_graphs.len().min(EXACT_VERIFY_ROWS)
    }

    /// The `rows` rows from `first` on, for a lane that holds `pos` tokens.
    pub(crate) fn lane_block<'a>(
        &self,
        state: &'a LanePtrs,
        pos: usize,
        (first, rows): (usize, usize),
    ) -> LaneBlock<'a> {
        let (topk, end) = (self.net.layers.cfg.topk, pos + rows);
        LaneBlock {
            state,
            first,
            rows,
            pos,
            keys: grid_keys(end, topk, self.max_seq_len, self.use_graph),
            sparse: end > topk,
        }
    }

    /// Feeds `tokens`, which are those of every block in turn, through the graph in `slot` if
    /// graphs are on. Each lane then is at the end of its block, until
    /// [`Self::commit_lane_rows`].
    ///
    /// The caller has checked every token and backed its cache rows ([`Self::begin`]). If this
    /// fails, the states of the lanes are undefined.
    pub(crate) fn run_lanes_verify(
        &mut self,
        blocks: &[LaneBlock<'_>],
        tokens: &[u32],
        slot: Option<&mut GraphSlot>,
    ) -> Result<(), String> {
        let total = tokens.len();
        let most = self.lanes_verify_rows();
        if total == 0 || total > most {
            return Err(format!(
                "a shared NemoChonk verify pass has 1..={most} rows, not {total}"
            ));
        }
        if !blocks_are_packed(blocks.iter().map(|b| (b.first, b.rows)), total) {
            return Err("the rows of a shared NemoChonk verify pass have gaps".into());
        }
        self.ctx.set_current().map_err(cuda)?;
        let ids: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        let positions: Vec<[u8; POS_BYTES]> = blocks
            .iter()
            .map(|b| (b.pos as i32).to_le_bytes())
            .collect();
        let enqueue = || -> Launch {
            let stream = &self.net.layers.stream;
            self.net.router_error.memset_zero(stream)?;
            self.net.d_tokens.copy_from_host(&ids, stream)?;
            for (block, pos) in blocks.iter().zip(&positions) {
                copy_to_device_async(block.state.pos, pos, stream)?;
            }
            let forward = |capture| self.net.forward_lane_blocks(blocks, total, capture);
            match slot {
                Some(slot) => slot.run_grid(stream, forward),
                None => forward(false),
            }
        };
        let enqueued = enqueue();
        // `ids` and `positions` must outlive the copies, so wait even after an error.
        let stream = &self.net.layers.stream;
        stream.synchronize().and(enqueued).map_err(cuda)?;
        self.net.check_router()
    }

    /// The greedy token after each of the first `rows` rows of the last pass.
    pub(crate) fn lanes_greedy(&self, rows: usize) -> Result<Vec<u32>, String> {
        let mut bytes = vec![0u8; rows * 8];
        let (from, stream) = (self.net.verify.argmax, &self.net.layers.stream);
        copy_from_device_on_stream(&mut bytes, from, stream).map_err(cuda)?;
        let rows = bytes.as_chunks::<8>().0.iter();
        Ok(rows
            .map(|r| u32::from_le_bytes([r[0], r[1], r[2], r[3]]))
            .collect())
    }

    /// Logits after `row` of the last pass.
    pub(crate) fn lanes_logits(&self, row: usize) -> Result<Vec<f32>, String> {
        let bytes = row * self.net.layers.cfg.vocab * 4;
        self.download_floats(self.net.verify.logits + bytes as u64)
    }

    /// The `(token, logit)` pairs that `rule` keeps of each of `rows` rows from `first` on, as in
    /// [`Self::forward_verify_sparse`]. A lane asks for its own rows, by its own rule.
    #[allow(clippy::type_complexity)]
    pub(crate) fn lanes_survivors(
        &self,
        (first, rows): (usize, usize),
        rule: nk::SurvivorRule,
        (scratch, out): (&DeviceBuffer, &DeviceBuffer),
    ) -> Result<Vec<Option<Vec<(u32, f32)>>>, String> {
        if scratch.len_bytes() < rows * nk::SURVIVOR_ROW_SCRATCH_BYTES
            || out.len_bytes() < rows * nk::SURVIVOR_ROW_BYTES
        {
            return Err(format!("no room for the survivors of {rows} verify rows"));
        }
        let l = &self.net.layers;
        let logits = self.net.verify.logits + (first * l.cfg.vocab * 4) as u64;
        let (scratch, out) = (scratch.as_device_ptr(), out.as_device_ptr());
        l.kernels
            .survivors(&l.stream, logits, (rows, l.cfg.vocab), rule, scratch, out)
            .map_err(cuda)?;
        let mut bytes = vec![0u8; rows * nk::SURVIVOR_ROW_BYTES];
        copy_from_device_on_stream(&mut bytes, out, &l.stream).map_err(cuda)?;
        Ok(nk::read_survivors(&bytes))
    }

    /// The hidden state after `row` of the last pass over several lanes, `[dim]` BF16. Those of
    /// the rows after it follow.
    pub(crate) fn lanes_hidden_ptr(&self, row: usize) -> u64 {
        let l = &self.net.layers;
        bf16_at(l.s.hiddens, row * l.cfg.dim)
    }

    /// Keeps the hidden state after `row` of the last pass as that of the current sequence, whose
    /// last token it is. Without this, nothing can draft after a [`Self::run_lanes`].
    pub(crate) fn keep_lane_hidden(&mut self, row: usize) -> Result<(), String> {
        let l = &self.net.layers;
        let (to, from) = (l.s.hidden, self.lanes_hidden_ptr(row));
        let copied = copy_device_async(to, from, l.cfg.dim * 2, &l.stream);
        l.stream.synchronize().and(copied).map_err(cuda)
    }

    /// Appends the first `consumed` tokens of the block `(first, rows)` of the last pass to the
    /// current sequence, whose block it must be, and drops the others: the recurrent state goes
    /// back to before the first dropped one, and the cache rows lie past the position. Logits and
    /// hidden state then describe the last consumed token.
    pub(crate) fn commit_lane_rows(
        &mut self,
        (first, rows): (usize, usize),
        consumed: usize,
    ) -> Result<(), String> {
        if consumed == 0 || consumed > rows {
            return Err(format!(
                "cannot commit {consumed} of {rows} verified tokens of a lane"
            ));
        }
        let logits = self.lanes_logits(first + consumed - 1)?;
        self.broken = true;
        if let Some(row) = kept_snapshot(first, rows, consumed) {
            let enqueued = self.restore_lane_snapshot(row);
            let stream = &self.net.layers.stream;
            stream.synchronize().and(enqueued).map_err(cuda)?;
        }
        self.keep_lane_hidden(first + consumed - 1)?;
        self.broken = false;
        self.pos += consumed;
        self.predicted = true;
        self.host_logits = OnceLock::from(logits);
        Ok(())
    }

    /// Enqueues the copies that make the recurrent state of the current sequence that from before
    /// `row` of the last pass.
    fn restore_lane_snapshot(&self, row: usize) -> Launch {
        let (st, g) = (&self.net.layers.stream, self.net.layers.cfg.gdp);
        let (conv, state) = (conv_state_bytes(g), recurrent_state_bytes(g));
        for block in &self.net.blocks {
            if let Mixer::Gdp(gdp) = &block.mixer {
                let conv_snap = snap_at(gdp.conv_snap, row, conv);
                copy_device_async(gdp.conv_state, conv_snap, conv, st)?;
                copy_device_async(gdp.state, snap_at(gdp.state_snap, row, state), state, st)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nemochonk_lane_blocks_cover_the_pass_without_gaps() {
        assert!(blocks_are_packed([(0, 4), (4, 3), (7, 1)], 8));
        assert!(blocks_are_packed([(0, 1)], 1));
        for (blocks, total) in [
            (&[(0, 4), (5, 3)][..], 8),
            (&[(0, 4), (3, 4)], 7),
            (&[(0, 4), (4, 0)], 4),
            (&[(1, 3)], 4),
            (&[(0, 4)], 5),
        ] {
            assert!(
                !blocks_are_packed(blocks.iter().copied(), total),
                "{blocks:?}"
            );
        }
    }

    /// Every row's state, as a stand-in for the recurrence: the sum of what was fed. Lanes that
    /// share a pass end where each would alone, whatever part of its drafts is taken back.
    #[test]
    fn nemochonk_lanes_roll_back_to_their_own_snapshots() {
        const BYTES: usize = 8;
        for rows in [[4, 4], [3, 2], [1, 4], [2, 1]] {
            for consumed in (1..=rows[0]).flat_map(|a| (1..=rows[1]).map(move |b| [a, b])) {
                let (mut live, mut snaps) = ([100u64, 200], vec![0u64; rows[0] + rows[1]]);
                let first = [0, rows[0]];
                let token = |lane: usize, row: usize| (10 * lane + row + 1) as u64;
                for lane in 0..2 {
                    for row in 0..rows[lane] {
                        let at = snap_at(0, first[lane] + row, BYTES) as usize / BYTES;
                        snaps[at] = live[lane];
                        live[lane] += token(lane, row);
                    }
                }
                for lane in 0..2 {
                    if let Some(row) = kept_snapshot(first[lane], rows[lane], consumed[lane]) {
                        assert!((first[lane]..first[lane] + rows[lane]).contains(&row));
                        live[lane] = snaps[row];
                    }
                    let fed: u64 = (0..consumed[lane]).map(|row| token(lane, row)).sum();
                    let want = [100, 200][lane] + fed;
                    assert_eq!(live[lane], want, "{rows:?} {consumed:?} lane {lane}");
                }
            }
        }
        // A lane without drafts has no snapshot, and needs none.
        assert_eq!(kept_snapshot(7, 1, 1), None);
    }
}
