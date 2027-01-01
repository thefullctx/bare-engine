//! Deterministic CPU tests for the NemoChonk multi-lane continuous batching scheduler.
//!
use bare_model::nemochonk_batch_sched::{
    estimate_multilane_state_bytes, solo_prefill_chunk_for_fast, BatchPolicy, BatchStep,
    LaneGeometry, LaneId, LaneState, NemoChonkBatchScheduler, SOLO_PREFILL_CHUNK_EXACT,
    SOLO_PREFILL_CHUNK_FAST,
};

fn policy(max_lanes: usize, chunk: usize, decode_priority: usize) -> BatchPolicy {
    BatchPolicy {
        max_lanes,
        prefill_chunk_tokens: chunk,
        decode_priority_steps: decode_priority,
    }
}

fn scheduler(max_lanes: usize, chunk: usize, decode_priority: usize) -> NemoChonkBatchScheduler {
    NemoChonkBatchScheduler::new(policy(max_lanes, chunk, decode_priority)).expect("valid policy")
}

fn solo_scheduler(
    max_lanes: usize,
    chunk: usize,
    solo_chunk: usize,
    decode_priority: usize,
) -> NemoChonkBatchScheduler {
    scheduler(max_lanes, chunk, decode_priority)
        .with_solo_prefill_chunk(solo_chunk)
        .expect("valid solo prefill chunk")
}

fn expect_prefill_chunk(
    sched: &mut NemoChonkBatchScheduler,
    expect_lane: Option<LaneId>,
    expect_len: usize,
) -> (LaneId, usize) {
    match sched.next_step() {
        BatchStep::PrefillChunk { lane, len, .. } => {
            if let Some(want) = expect_lane {
                assert_eq!(lane, want, "prefill lane mismatch");
            }
            assert_eq!(len, expect_len, "prefill chunk length mismatch");
            (lane, len)
        }
        other => panic!("expected PrefillChunk len={expect_len}, got {other:?}"),
    }
}

fn apply_progress(sched: &mut NemoChonkBatchScheduler, step: &BatchStep) {
    match step {
        BatchStep::PrefillChunk { lane, len, .. } => {
            sched
                .complete_prefill_chunk(*lane, *len)
                .expect("complete prefill chunk");
        }
        BatchStep::SingleLaneSpeculative { lane } => {
            sched
                .record_decode_token(*lane, 7, false)
                .expect("record decode token while draining prefill");
        }
        BatchStep::BatchedDecode { lanes } => {
            for &lane in lanes {
                sched
                    .record_decode_token(lane, 7, false)
                    .expect("record batched decode token while draining prefill");
            }
        }
        BatchStep::Idle => panic!("scheduler went Idle while draining work"),
    }
}

fn drain_prefill(sched: &mut NemoChonkBatchScheduler, lane: LaneId) {
    if sched.lane_state(lane) == Some(LaneState::Decoding) {
        return;
    }
    for _ in 0..256 {
        let step = sched.next_step();
        apply_progress(&mut *sched, &step);
        if sched.lane_state(lane) == Some(LaneState::Decoding) {
            return;
        }
    }
    panic!("lane {lane:?} did not reach Decoding");
}

fn finish_prefill_all(sched: &mut NemoChonkBatchScheduler) {
    for _ in 0..256 {
        let prefilling = (0..4).any(|i| {
            matches!(
                sched.lane_state(LaneId(i)),
                Some(LaneState::Prefilling { .. })
            )
        });
        if !prefilling {
            return;
        }
        let step = sched.next_step();
        apply_progress(sched, &step);
    }
    panic!("prefills did not complete");
}

fn record_trace(sched: &mut NemoChonkBatchScheduler, steps: usize) -> Vec<BatchStep> {
    let mut trace = Vec::new();
    for _ in 0..steps {
        let step = sched.next_step();
        match &step {
            BatchStep::PrefillChunk { lane, len, .. } => {
                sched
                    .complete_prefill_chunk(*lane, *len)
                    .expect("complete traced prefill");
            }
            BatchStep::SingleLaneSpeculative { lane } => {
                sched
                    .record_decode_token(*lane, 7, false)
                    .expect("record traced single decode");
            }
            BatchStep::BatchedDecode { lanes } => {
                for &lane in lanes {
                    sched
                        .record_decode_token(lane, 7, false)
                        .expect("record traced batched decode");
                }
            }
            BatchStep::Idle => {}
        }
        let idle = matches!(step, BatchStep::Idle);
        trace.push(step);
        if idle {
            break;
        }
    }
    trace
}

#[test]
fn policy_rejects_max_lanes_zero_and_five() {
    let zero = NemoChonkBatchScheduler::new(policy(0, 512, 4)).unwrap_err();
    assert!(
        zero.contains("max_lanes") && zero.contains("1..=4"),
        "zero max_lanes error should name the 1..=4 range, got {zero}"
    );
    let five = NemoChonkBatchScheduler::new(policy(5, 512, 4)).unwrap_err();
    assert!(
        five.contains("max_lanes") && five.contains("1..=4"),
        "max_lanes=5 error should name the 1..=4 range, got {five}"
    );
    assert!(NemoChonkBatchScheduler::new(policy(1, 512, 4)).is_ok());
    assert!(NemoChonkBatchScheduler::new(policy(4, 2048, 4)).is_ok());
}

#[test]
fn policy_rejects_zero_prefill_chunk_tokens() {
    let err = NemoChonkBatchScheduler::new(policy(2, 0, 4)).unwrap_err();
    assert!(
        err.contains("prefill_chunk_tokens"),
        "zero chunk size should be rejected, got {err}"
    );
}

#[test]
fn idle_scheduler_returns_idle() {
    let mut sched = scheduler(4, 512, 4);
    assert_eq!(sched.next_step(), BatchStep::Idle);
    assert_eq!(sched.active_lanes(), 0);
    assert_eq!(sched.lane_state(LaneId(0)), Some(LaneState::Empty));
    assert_eq!(sched.lane_state(LaneId(4)), None);
}

#[test]
fn single_request_prefill_then_speculative_eos_release_idle() {
    let mut sched = scheduler(2, 512, 4);
    let (lane, prefix_len) = sched
        .submit(1, vec![11, 12, 13], 8)
        .expect("submit single request");
    assert_eq!(lane, LaneId(0));
    assert_eq!(prefix_len, 0);
    assert_eq!(
        sched.lane_state(lane),
        Some(LaneState::Prefilling { done: 0, total: 3 })
    );

    match sched.next_step() {
        BatchStep::PrefillChunk {
            lane: step_lane,
            start,
            len,
        } => {
            assert_eq!(step_lane, lane);
            assert_eq!(start, 0);
            assert_eq!(len, 3);
            sched.complete_prefill_chunk(lane, len).unwrap();
        }
        other => panic!("expected PrefillChunk, got {other:?}"),
    }
    assert_eq!(sched.lane_state(lane), Some(LaneState::Decoding));

    match sched.next_step() {
        BatchStep::SingleLaneSpeculative { lane: step_lane } => {
            assert_eq!(step_lane, lane);
        }
        other => panic!("expected SingleLaneSpeculative for one decoder, got {other:?}"),
    }
    sched.record_decode_token(lane, 99, true).unwrap();
    assert_eq!(sched.lane_state(lane), Some(LaneState::Finished));
    assert_eq!(sched.next_step(), BatchStep::Idle);

    sched.release_lane(lane).unwrap();
    assert_eq!(sched.lane_state(lane), Some(LaneState::Empty));
    assert_eq!(sched.next_step(), BatchStep::Idle);
    assert_eq!(sched.active_lanes(), 0);
}

#[test]
fn two_three_and_four_decoding_lanes_emit_sorted_batched_decode() {
    for n in 2..=4 {
        let mut sched = scheduler(4, 512, 8);
        let mut assigned = Vec::new();
        for i in 0..n {
            let (lane, _) = sched
                .submit(100 + i as u64, vec![1, 2, 3], 64)
                .unwrap_or_else(|e| panic!("submit lane {i}: {e}"));
            assigned.push(lane);
        }
        finish_prefill_all(&mut sched);
        match sched.next_step() {
            BatchStep::BatchedDecode { lanes } => {
                assert_eq!(lanes.len(), n);
                let mut sorted = lanes.clone();
                sorted.sort();
                assert_eq!(lanes, sorted, "BatchedDecode lanes must be sorted");
                assert_eq!(lanes, assigned);
            }
            other => panic!("expected BatchedDecode for {n} lanes, got {other:?}"),
        }
    }
}

#[test]
fn batched_decode_switches_back_to_single_when_one_lane_finishes_or_cancels() {
    let mut sched = scheduler(2, 512, 8);
    let (a, _) = sched.submit(1, vec![1, 2], 64).unwrap();
    let (b, _) = sched.submit(2, vec![3, 4], 64).unwrap();
    finish_prefill_all(&mut sched);

    match sched.next_step() {
        BatchStep::BatchedDecode { lanes } => assert_eq!(lanes, vec![a, b]),
        other => panic!("expected BatchedDecode, got {other:?}"),
    }
    sched.record_decode_token(a, 10, false).unwrap();
    sched.record_decode_token(b, 20, true).unwrap();
    assert_eq!(sched.lane_state(b), Some(LaneState::Finished));
    match sched.next_step() {
        BatchStep::SingleLaneSpeculative { lane } => assert_eq!(lane, a),
        other => panic!("expected SingleLaneSpeculative after one finish, got {other:?}"),
    }
    sched.record_decode_token(a, 11, false).unwrap();

    sched.release_lane(b).unwrap();
    let (c, _) = sched.submit(3, vec![5, 6], 64).unwrap();
    finish_prefill_all(&mut sched);
    match sched.next_step() {
        BatchStep::BatchedDecode { lanes } => {
            let mut expect = vec![a, c];
            expect.sort();
            assert_eq!(lanes, expect);
        }
        other => panic!("expected BatchedDecode after re-admit, got {other:?}"),
    }
    sched.record_decode_token(a, 12, false).unwrap();
    sched.record_decode_token(c, 21, false).unwrap();
    sched.cancel(c).unwrap();
    assert_eq!(sched.lane_state(c), Some(LaneState::Cancelled));
    match sched.next_step() {
        BatchStep::SingleLaneSpeculative { lane } => assert_eq!(lane, a),
        other => panic!("expected SingleLaneSpeculative after cancel, got {other:?}"),
    }
}

#[test]
fn chunked_prefill_respects_chunk_size_and_final_partial_chunk() {
    let mut sched = scheduler(1, 4, 2);
    let prompt: Vec<u32> = (0..10).collect();
    let (lane, prefix_len) = sched.submit(1, prompt, 4).unwrap();
    assert_eq!(prefix_len, 0);

    let expected = [(0, 4), (4, 4), (8, 2)];
    for (start, len) in expected {
        match sched.next_step() {
            BatchStep::PrefillChunk {
                lane: step_lane,
                start: step_start,
                len: step_len,
            } => {
                assert_eq!(step_lane, lane);
                assert_eq!(step_start, start);
                assert_eq!(step_len, len);
                sched.complete_prefill_chunk(lane, step_len).unwrap();
            }
            other => panic!("expected PrefillChunk start={start} len={len}, got {other:?}"),
        }
    }
    assert_eq!(sched.lane_state(lane), Some(LaneState::Decoding));
}

#[test]
fn fairness_prefill_does_not_starve_decode_and_decode_does_not_starve_prefill() {
    let mut sched = scheduler(2, 4, 3);
    let (decode_lane, _) = sched.submit(1, vec![1, 2], 64).unwrap();
    drain_prefill(&mut sched, decode_lane);
    assert_eq!(sched.lane_state(decode_lane), Some(LaneState::Decoding));

    let long_prompt: Vec<u32> = (100..124).collect();
    let (prefill_lane, _) = sched.submit(2, long_prompt, 8).unwrap();
    assert_eq!(
        sched.lane_state(prefill_lane),
        Some(LaneState::Prefilling { done: 0, total: 24 })
    );

    let mut consecutive_decode = 0usize;
    let mut saw_prefill_while_decoding = false;
    let mut decode_steps = 0usize;
    let mut prefill_steps = 0usize;
    for _ in 0..40 {
        match sched.next_step() {
            BatchStep::SingleLaneSpeculative { lane } => {
                assert_eq!(lane, decode_lane);
                consecutive_decode += 1;
                decode_steps += 1;
                assert!(
                    consecutive_decode <= 3,
                    "decode ran {consecutive_decode} consecutive steps past decode_priority_steps"
                );
                sched.record_decode_token(lane, 7, false).unwrap();
            }
            BatchStep::PrefillChunk { lane, len, .. } => {
                assert_eq!(lane, prefill_lane);
                if decode_steps > 0 {
                    saw_prefill_while_decoding = true;
                    assert!(
                        consecutive_decode == 3 || consecutive_decode == 0,
                        "prefill should run after the decode budget, consecutive_decode={consecutive_decode}"
                    );
                }
                consecutive_decode = 0;
                prefill_steps += 1;
                sched.complete_prefill_chunk(lane, len).unwrap();
            }
            BatchStep::BatchedDecode { lanes } => {
                panic!("second lane should still be prefilling, got BatchedDecode {lanes:?}");
            }
            BatchStep::Idle => panic!("scheduler went idle while work remained"),
        }
        if sched.lane_state(prefill_lane) == Some(LaneState::Decoding) {
            break;
        }
    }
    assert!(
        saw_prefill_while_decoding,
        "waiting prefill never ran while decode was active"
    );
    assert!(
        decode_steps >= 3,
        "active decode was starved by long prefill"
    );
    assert!(prefill_steps >= 6, "long prefill did not advance in chunks");
    assert_eq!(sched.lane_state(prefill_lane), Some(LaneState::Decoding));
}

#[test]
fn prefix_affinity_reuses_longest_matching_lane_and_prefills_only_suffix() {
    let mut sched = scheduler(2, 512, 4);

    let (lane0, _) = sched.submit(1, vec![1, 2, 3], 8).unwrap();
    drain_prefill(&mut sched, lane0);
    sched.record_decode_token(lane0, 4, false).unwrap();
    sched.record_decode_token(lane0, 5, true).unwrap();
    assert_eq!(sched.lane_state(lane0), Some(LaneState::Finished));

    let (lane1, _) = sched.submit(2, vec![1, 2, 9], 8).unwrap();
    assert_eq!(lane1, LaneId(1));
    drain_prefill(&mut sched, lane1);
    sched.record_decode_token(lane1, 8, true).unwrap();
    sched.release_lane(lane0).unwrap();
    sched.release_lane(lane1).unwrap();

    let prompt = vec![1, 2, 3, 4, 77, 78];
    let best = sched.best_lane_for_prefix(&prompt).expect("reusable lane");
    assert_eq!(best, (LaneId(0), 4));

    let (lane, prefix_len) = sched.submit(3, prompt, 4).unwrap();
    assert_eq!(lane, LaneId(0));
    assert_eq!(prefix_len, 4);
    assert_eq!(
        sched.lane_state(lane),
        Some(LaneState::Prefilling { done: 4, total: 6 })
    );
    match sched.next_step() {
        BatchStep::PrefillChunk { start, len, .. } => {
            assert_eq!(start, 4, "only the uncached suffix should prefill");
            assert_eq!(len, 2);
        }
        other => panic!("expected suffix PrefillChunk, got {other:?}"),
    }
}

#[test]
fn prefix_tie_breaking_selects_lowest_lane_id() {
    let mut sched = scheduler(3, 512, 4);
    let (lane0, _) = sched.submit(0, vec![4, 5, 6], 8).unwrap();
    drain_prefill(&mut sched, lane0);
    sched.record_decode_token(lane0, 9, true).unwrap();
    let (lane1, _) = sched.submit(1, vec![4, 5, 6], 8).unwrap();
    assert_eq!((lane0, lane1), (LaneId(0), LaneId(1)));
    drain_prefill(&mut sched, lane1);
    sched.record_decode_token(lane1, 9, true).unwrap();
    sched.release_lane(lane0).unwrap();
    sched.release_lane(lane1).unwrap();
    let prompt = vec![4, 5, 6, 7];
    assert_eq!(
        sched.best_lane_for_prefix(&prompt),
        Some((LaneId(0), 3)),
        "equal prefix lengths must pick the lowest LaneId"
    );
    let (lane, prefix_len) = sched.submit(9, prompt, 2).unwrap();
    assert_eq!(lane, LaneId(0));
    assert_eq!(prefix_len, 3);
}

#[test]
fn capacity_rejection_when_all_lanes_are_occupied() {
    let mut sched = scheduler(2, 512, 4);
    sched.submit(1, vec![1], 4).unwrap();
    sched.submit(2, vec![2], 4).unwrap();
    let err = sched.submit(3, vec![3], 4).unwrap_err();
    assert!(
        err.contains("busy") || err.contains("capacity") || err.contains("occupied"),
        "full scheduler should reject with a clear occupancy error, got {err}"
    );
    assert_eq!(sched.active_lanes(), 2);
}

#[test]
fn cancellation_mid_prefill_and_mid_decode_reclaims_lane() {
    let mut sched = scheduler(2, 4, 4);
    let (prefill_lane, _) = sched.submit(1, (0..12).collect(), 8).unwrap();
    match sched.next_step() {
        BatchStep::PrefillChunk { lane, len, .. } => {
            assert_eq!(lane, prefill_lane);
            sched.complete_prefill_chunk(lane, len).unwrap();
        }
        other => panic!("expected first prefill chunk, got {other:?}"),
    }
    sched.cancel(prefill_lane).unwrap();
    assert_eq!(sched.lane_state(prefill_lane), Some(LaneState::Cancelled));
    assert_eq!(sched.next_step(), BatchStep::Idle);
    sched.release_lane(prefill_lane).unwrap();
    assert_eq!(sched.lane_state(prefill_lane), Some(LaneState::Empty));

    let (decode_lane, _) = sched.submit(2, vec![1, 2, 3], 8).unwrap();
    drain_prefill(&mut sched, decode_lane);
    match sched.next_step() {
        BatchStep::SingleLaneSpeculative { lane } => {
            sched.record_decode_token(lane, 4, false).unwrap();
        }
        other => panic!("expected decode before cancel, got {other:?}"),
    }
    sched.cancel(decode_lane).unwrap();
    assert_eq!(sched.lane_state(decode_lane), Some(LaneState::Cancelled));
    assert_eq!(sched.next_step(), BatchStep::Idle);
    sched.release_lane(decode_lane).unwrap();

    // Cancelled prefix keeps only committed tokens, so a matching follow-up can reuse them.
    let (reused, prefix_len) = sched.submit(3, vec![1, 2, 3, 4, 5], 4).unwrap();
    assert_eq!(reused, decode_lane);
    assert_eq!(prefix_len, 4);
}

#[test]
fn max_new_tokens_completion_transitions_to_finished() {
    let mut sched = scheduler(1, 512, 2);
    let (lane, _) = sched.submit(1, vec![1, 2], 2).unwrap();
    drain_prefill(&mut sched, lane);
    sched.record_decode_token(lane, 10, false).unwrap();
    assert_eq!(sched.lane_state(lane), Some(LaneState::Decoding));
    sched.record_decode_token(lane, 11, false).unwrap();
    assert_eq!(sched.lane_state(lane), Some(LaneState::Finished));
    let err = sched.record_decode_token(lane, 12, false).unwrap_err();
    assert!(!err.is_empty());
    assert_eq!(sched.next_step(), BatchStep::Idle);
}

#[test]
fn invalid_lane_id_and_illegal_state_transitions_return_err() {
    let mut sched = scheduler(2, 512, 2);
    assert!(sched.complete_prefill_chunk(LaneId(9), 1).is_err());
    assert!(sched.record_decode_token(LaneId(9), 1, false).is_err());
    assert!(sched.cancel(LaneId(9)).is_err());
    assert!(sched.release_lane(LaneId(9)).is_err());
    assert_eq!(sched.lane_state(LaneId(9)), None);

    assert!(sched.complete_prefill_chunk(LaneId(0), 1).is_err());
    assert!(sched.record_decode_token(LaneId(0), 1, false).is_err());
    assert!(sched.cancel(LaneId(0)).is_err());
    assert!(sched.release_lane(LaneId(0)).is_err());

    let (lane, _) = sched.submit(1, vec![1, 2, 3], 4).unwrap();
    assert!(sched.record_decode_token(lane, 1, false).is_err());
    assert!(sched.release_lane(lane).is_err());
    drain_prefill(&mut sched, lane);
    assert!(sched.complete_prefill_chunk(lane, 1).is_err());
    sched.record_decode_token(lane, 8, true).unwrap();
    assert!(sched.complete_prefill_chunk(lane, 1).is_err());
    assert!(sched.record_decode_token(lane, 9, false).is_err());
    sched.release_lane(lane).unwrap();
    assert!(sched.cancel(lane).is_err());
}

#[test]
fn estimate_multilane_state_bytes_matches_95b_geometry_and_rejects_overflow() {
    let geom = LaneGeometry::nemochonk_95b_default();
    let gdp = 32u64 * 24 * 64 * 128 * 4;
    assert_eq!(gdp, 25_165_824);
    let conv = 32u64 * 18_432 * 3 * 2;
    assert_eq!(conv, 3_538_944);
    let fixed = gdp + conv;
    let mib = fixed as f64 / (1024.0 * 1024.0);
    assert!(
        (27.0..30.0).contains(&mib),
        "GDP+conv should land near 28-30 MiB/lane, got {mib:.2} MiB ({fixed} bytes)"
    );

    let tokens = 1024usize;
    let one = estimate_multilane_state_bytes(geom, 1, tokens).unwrap();
    assert_eq!(one, fixed + (tokens as u64) * 5280);
    let four = estimate_multilane_state_bytes(geom, 4, tokens).unwrap();
    assert_eq!(four, one * 4);

    assert!(estimate_multilane_state_bytes(geom, 0, tokens).is_err());
    assert!(estimate_multilane_state_bytes(geom, 1, usize::MAX).is_err());
    assert!(estimate_multilane_state_bytes(geom, usize::MAX, 1).is_err());
}

#[test]
fn deterministic_replay_across_identical_operation_sequences() {
    fn run() -> Vec<BatchStep> {
        let mut sched = scheduler(3, 4, 2);
        sched.submit(1, vec![1, 2, 3, 4, 5], 6).unwrap();
        sched.submit(2, vec![9, 8, 7], 6).unwrap();
        record_trace(&mut sched, 24)
    }
    let a = run();
    let b = run();
    assert_eq!(a, b, "identical schedules must replay identically");
    assert!(
        a.iter()
            .any(|s| matches!(s, BatchStep::PrefillChunk { .. })),
        "replay should include prefill chunks"
    );
    assert!(
        a.iter().any(|s| matches!(
            s,
            BatchStep::SingleLaneSpeculative { .. } | BatchStep::BatchedDecode { .. }
        )),
        "replay should include decode steps"
    );
}

#[test]
fn full_prefix_hit_skips_prefill_and_enters_decoding() {
    let mut sched = scheduler(1, 512, 2);
    let (lane, _) = sched.submit(1, vec![1, 2, 3], 4).unwrap();
    drain_prefill(&mut sched, lane);
    sched.record_decode_token(lane, 4, true).unwrap();
    sched.release_lane(lane).unwrap();

    let (lane, prefix_len) = sched.submit(2, vec![1, 2, 3], 4).unwrap();
    assert_eq!(prefix_len, 3);
    assert_eq!(sched.lane_state(lane), Some(LaneState::Decoding));
    match sched.next_step() {
        BatchStep::SingleLaneSpeculative { lane: step_lane } => assert_eq!(step_lane, lane),
        other => panic!("full cache hit should decode immediately, got {other:?}"),
    }
}

#[test]
fn submit_rejects_empty_prompt_and_zero_max_new_tokens() {
    let mut sched = scheduler(1, 512, 2);
    assert!(sched.submit(1, vec![], 4).is_err());
    assert!(sched.submit(2, vec![1, 2], 0).is_err());
}

#[test]
fn default_solo_prefill_chunk_tokens_equals_policy_chunk() {
    let sched = scheduler(2, 512, 4);
    assert_eq!(sched.solo_prefill_chunk_tokens(), 512);
    let other = scheduler(1, 2048, 2);
    assert_eq!(other.solo_prefill_chunk_tokens(), 2048);
}

#[test]
fn with_solo_prefill_chunk_rejects_zero_and_below_policy_chunk() {
    let zero = NemoChonkBatchScheduler::new(policy(2, 512, 4))
        .expect("valid policy")
        .with_solo_prefill_chunk(0)
        .unwrap_err();
    assert!(
        !zero.is_empty(),
        "solo chunk 0 should be rejected, got empty error"
    );
    let below = NemoChonkBatchScheduler::new(policy(2, 512, 4))
        .expect("valid policy")
        .with_solo_prefill_chunk(256)
        .unwrap_err();
    assert!(
        !below.is_empty(),
        "solo chunk 256 below policy 512 should be rejected, got empty error"
    );
    let equal = NemoChonkBatchScheduler::new(policy(2, 512, 4))
        .expect("valid policy")
        .with_solo_prefill_chunk(512)
        .expect("solo chunk equal to policy chunk is valid");
    assert_eq!(equal.solo_prefill_chunk_tokens(), 512);
    let raised = NemoChonkBatchScheduler::new(policy(2, 512, 4))
        .expect("valid policy")
        .with_solo_prefill_chunk(2048)
        .expect("solo chunk 2048 is valid");
    assert_eq!(raised.solo_prefill_chunk_tokens(), 2048);
}

#[test]
fn solo_prefill_emits_2048_token_chunks_and_complete_succeeds() {
    let mut sched = solo_scheduler(2, 512, 2048, 4);
    let prompt: Vec<u32> = (0..5000).collect();
    let (lane, prefix_len) = sched.submit(1, prompt, 8).unwrap();
    assert_eq!(prefix_len, 0);

    let (step_lane, len) = expect_prefill_chunk(&mut sched, Some(lane), 2048);
    sched
        .complete_prefill_chunk(step_lane, len)
        .expect("complete 2048-token solo chunk");
    assert_eq!(
        sched.lane_state(lane),
        Some(LaneState::Prefilling {
            done: 2048,
            total: 5000
        })
    );

    let (_, len) = expect_prefill_chunk(&mut sched, Some(lane), 2048);
    sched.complete_prefill_chunk(lane, len).unwrap();
    let (_, len) = expect_prefill_chunk(&mut sched, Some(lane), 904);
    sched.complete_prefill_chunk(lane, len).unwrap();
    assert_eq!(sched.lane_state(lane), Some(LaneState::Decoding));
}

#[test]
fn concurrent_prefilling_lane_drops_solo_chunks_to_policy_size() {
    let mut sched = solo_scheduler(2, 512, 2048, 4);
    let long_a: Vec<u32> = (0..5000).collect();
    let (lane_a, _) = sched.submit(1, long_a, 8).unwrap();
    let (_, len) = expect_prefill_chunk(&mut sched, Some(lane_a), 2048);
    sched.complete_prefill_chunk(lane_a, len).unwrap();

    let long_b: Vec<u32> = (10_000..15_000).collect();
    let (lane_b, _) = sched.submit(2, long_b, 8).unwrap();
    assert_ne!(lane_a, lane_b);

    let (first, len) = expect_prefill_chunk(&mut sched, None, 512);
    assert!(first == lane_a || first == lane_b);
    sched.complete_prefill_chunk(first, len).unwrap();
    let (second, len) = expect_prefill_chunk(&mut sched, None, 512);
    assert_ne!(second, first);
    sched.complete_prefill_chunk(second, len).unwrap();
}

#[test]
fn concurrent_decoding_lane_drops_solo_chunks_to_policy_size() {
    let mut sched = solo_scheduler(2, 512, 2048, 1);
    let (decode_lane, _) = sched.submit(1, vec![1, 2, 3], 64).unwrap();
    drain_prefill(&mut sched, decode_lane);
    assert_eq!(sched.lane_state(decode_lane), Some(LaneState::Decoding));

    let long_prompt: Vec<u32> = (100..5100).collect();
    let (prefill_lane, _) = sched.submit(2, long_prompt, 8).unwrap();
    assert_eq!(
        sched.lane_state(prefill_lane),
        Some(LaneState::Prefilling {
            done: 0,
            total: 5000
        })
    );

    let mut saw_policy_chunk = false;
    for _ in 0..8 {
        match sched.next_step() {
            BatchStep::SingleLaneSpeculative { lane } => {
                assert_eq!(lane, decode_lane);
                sched.record_decode_token(lane, 7, false).unwrap();
            }
            BatchStep::PrefillChunk { lane, len, .. } => {
                assert_eq!(lane, prefill_lane);
                assert_eq!(
                    len, 512,
                    "prefill beside an active decoder must use the 512-token policy chunk"
                );
                sched.complete_prefill_chunk(lane, len).unwrap();
                saw_policy_chunk = true;
                break;
            }
            other => panic!("expected decode or 512-token prefill, got {other:?}"),
        }
    }
    assert!(
        saw_policy_chunk,
        "prefilling lane never ran while the second lane was decoding"
    );
}

#[test]
fn remaining_solo_prefill_returns_to_2048_after_second_lane_released() {
    let mut sched = solo_scheduler(2, 512, 2048, 1);

    let long_a: Vec<u32> = (0..8000).collect();
    let (lane_a, _) = sched.submit(1, long_a, 8).unwrap();
    let (_, len) = expect_prefill_chunk(&mut sched, Some(lane_a), 2048);
    sched.complete_prefill_chunk(lane_a, len).unwrap();

    let long_b: Vec<u32> = (20_000..25_000).collect();
    let (lane_b, _) = sched.submit(2, long_b, 8).unwrap();
    let (busy, len) = expect_prefill_chunk(&mut sched, None, 512);
    sched.complete_prefill_chunk(busy, len).unwrap();

    sched.cancel(lane_b).unwrap();
    sched.release_lane(lane_b).unwrap();
    assert_eq!(sched.lane_state(lane_b), Some(LaneState::Empty));
    let (_, len) = expect_prefill_chunk(&mut sched, Some(lane_a), 2048);
    sched.complete_prefill_chunk(lane_a, len).unwrap();

    let (decode_lane, _) = sched.submit(3, vec![9, 8, 7], 4).unwrap();
    drain_prefill(&mut sched, decode_lane);
    match sched.next_step() {
        BatchStep::SingleLaneSpeculative { lane } => {
            assert_eq!(lane, decode_lane);
            sched.record_decode_token(lane, 7, true).unwrap();
        }
        BatchStep::PrefillChunk { lane, len, .. } => {
            assert_eq!(lane, lane_a);
            assert_eq!(len, 512);
            sched.complete_prefill_chunk(lane, len).unwrap();
            loop {
                match sched.next_step() {
                    BatchStep::SingleLaneSpeculative { lane } if lane == decode_lane => {
                        sched.record_decode_token(lane, 7, true).unwrap();
                        break;
                    }
                    BatchStep::PrefillChunk { lane, len, .. } => {
                        assert_eq!(lane, lane_a);
                        assert_eq!(len, 512);
                        sched.complete_prefill_chunk(lane, len).unwrap();
                    }
                    other => panic!("expected decode finish or 512 prefill, got {other:?}"),
                }
            }
        }
        other => panic!("expected decode or interleaved prefill, got {other:?}"),
    }
    assert_eq!(sched.lane_state(decode_lane), Some(LaneState::Finished));
    sched.release_lane(decode_lane).unwrap();
    let (_, len) = expect_prefill_chunk(&mut sched, Some(lane_a), 2048);
    sched.complete_prefill_chunk(lane_a, len).unwrap();
}

#[test]
fn complete_prefill_chunk_rejects_2049_when_remaining_exceeds_solo_chunk() {
    let mut sched = solo_scheduler(1, 512, 2048, 2);
    let prompt: Vec<u32> = (0..5000).collect();
    let (lane, _) = sched.submit(1, prompt, 4).unwrap();
    match sched.next_step() {
        BatchStep::PrefillChunk { len, .. } => assert_eq!(len, 2048),
        other => panic!("expected 2048-token solo PrefillChunk, got {other:?}"),
    }
    let err = sched.complete_prefill_chunk(lane, 2049).unwrap_err();
    assert!(
        err.contains("2049") || err.contains("chunk"),
        "completing 2049 tokens with remaining > 2049 should fail, got {err}"
    );
    assert_eq!(
        sched.lane_state(lane),
        Some(LaneState::Prefilling {
            done: 0,
            total: 5000
        })
    );
    sched.complete_prefill_chunk(lane, 2048).unwrap();
}

#[test]
fn submit_on_lane_uses_the_given_idle_lane_and_its_prefix() {
    let mut sched = scheduler(3, 4, 1);
    sched.sync_lane_cache(LaneId(0), vec![1, 2, 3, 4]).unwrap();
    sched.sync_lane_cache(LaneId(1), vec![1, 2, 9]).unwrap();
    // `submit` would take lane 0, which has the longest prefix.
    let prompt = vec![1, 2, 3, 4, 5];
    assert_eq!(
        sched.best_lane_for_prefix(&prompt),
        Some((LaneId(0), 4)),
        "precondition"
    );
    assert_eq!(sched.submit_on_lane(LaneId(1), 1, prompt.clone(), 8), Ok(2));
    assert_eq!(
        sched.lane_state(LaneId(1)),
        Some(LaneState::Prefilling { done: 2, total: 5 })
    );
    assert_eq!(sched.lane_state(LaneId(0)), Some(LaneState::Empty));
    assert_eq!(sched.active_lanes(), 1);
    assert_eq!(
        sched.next_step(),
        BatchStep::PrefillChunk {
            lane: LaneId(1),
            start: 2,
            len: 3
        }
    );
    // Lane 0 keeps its cache, and an empty lane has no prefix.
    assert_eq!(sched.best_lane_for_prefix(&prompt), Some((LaneId(0), 4)));
    assert_eq!(sched.submit_on_lane(LaneId(2), 2, prompt, 8), Ok(0));
}

#[test]
fn submit_on_lane_with_the_whole_prompt_cached_decodes() {
    let mut sched = scheduler(2, 4, 1);
    sched.sync_lane_cache(LaneId(1), vec![1, 2, 3, 4]).unwrap();
    assert_eq!(sched.submit_on_lane(LaneId(1), 1, vec![1, 2, 3], 8), Ok(3));
    assert_eq!(sched.lane_state(LaneId(1)), Some(LaneState::Decoding));
}

#[test]
fn submit_on_lane_rejects_bad_lanes_and_requests() {
    let mut sched = scheduler(2, 4, 1);
    assert!(sched.submit_on_lane(LaneId(2), 1, vec![1], 8).is_err());
    // The same errors as `submit`.
    for (prompt, max_new) in [(vec![], 8), (vec![1], 0)] {
        let want = sched.submit(1, prompt.clone(), max_new).unwrap_err();
        let got = sched.submit_on_lane(LaneId(0), 1, prompt, max_new);
        assert_eq!(got, Err(want));
    }
    assert_eq!(sched.active_lanes(), 0);

    assert_eq!(sched.submit_on_lane(LaneId(0), 1, vec![1, 2], 8), Ok(0));
    assert!(sched.submit_on_lane(LaneId(0), 2, vec![3], 8).is_err());
    assert_eq!(
        sched.lane_state(LaneId(0)),
        Some(LaneState::Prefilling { done: 0, total: 2 })
    );
    // Cancelled but not released still counts as occupied.
    sched.cancel(LaneId(0)).unwrap();
    assert!(sched.submit_on_lane(LaneId(0), 3, vec![3], 8).is_err());
    sched.release_lane(LaneId(0)).unwrap();
    assert_eq!(sched.submit_on_lane(LaneId(0), 4, vec![3], 8), Ok(0));
}

#[test]
fn solo_prefill_chunk_constants_and_fast_mapping() {
    assert_eq!(SOLO_PREFILL_CHUNK_EXACT, 2048);
    assert_eq!(SOLO_PREFILL_CHUNK_FAST, 4096);
    assert_eq!(solo_prefill_chunk_for_fast(false), 2048);
    assert_eq!(solo_prefill_chunk_for_fast(true), 4096);
    assert_eq!(solo_prefill_chunk_for_fast(false), SOLO_PREFILL_CHUNK_EXACT);
    assert_eq!(solo_prefill_chunk_for_fast(true), SOLO_PREFILL_CHUNK_FAST);
}

#[test]
fn with_fast_solo_prefill_chunk_exact_emits_2048_and_rejects_2049() {
    let mut sched = scheduler(1, 512, 2)
        .with_fast_solo_prefill_chunk(false)
        .expect("exact solo chunk is valid");
    assert_eq!(sched.solo_prefill_chunk_tokens(), 2048);

    let prompt: Vec<u32> = (0..5000).collect();
    let (lane, _) = sched.submit(1, prompt, 4).unwrap();
    match sched.next_step() {
        BatchStep::PrefillChunk { len, .. } => assert_eq!(len, 2048),
        other => panic!("expected 2048-token solo PrefillChunk, got {other:?}"),
    }
    let err = sched.complete_prefill_chunk(lane, 2049).unwrap_err();
    assert!(
        err.contains("2049") || err.contains("chunk"),
        "completing 2049 tokens with remaining > 2048 should fail, got {err}"
    );
    assert_eq!(
        sched.lane_state(lane),
        Some(LaneState::Prefilling {
            done: 0,
            total: 5000
        })
    );
    sched.complete_prefill_chunk(lane, 2048).unwrap();
}

#[test]
fn with_fast_solo_prefill_chunk_fast_emits_4096_and_rejects_4097() {
    let mut sched = scheduler(1, 512, 2)
        .with_fast_solo_prefill_chunk(true)
        .expect("fast solo chunk is valid");
    assert_eq!(sched.solo_prefill_chunk_tokens(), 4096);

    let prompt: Vec<u32> = (0..9000).collect();
    let (lane, _) = sched.submit(1, prompt, 4).unwrap();
    match sched.next_step() {
        BatchStep::PrefillChunk { len, .. } => assert_eq!(len, 4096),
        other => panic!("expected 4096-token solo PrefillChunk, got {other:?}"),
    }
    let err = sched.complete_prefill_chunk(lane, 4097).unwrap_err();
    assert!(
        err.contains("4097") || err.contains("chunk"),
        "completing 4097 tokens with remaining > 4096 should fail, got {err}"
    );
    assert_eq!(
        sched.lane_state(lane),
        Some(LaneState::Prefilling {
            done: 0,
            total: 9000
        })
    );
    sched.complete_prefill_chunk(lane, 4096).unwrap();
    let (_, len) = expect_prefill_chunk(&mut sched, Some(lane), 4096);
    sched.complete_prefill_chunk(lane, len).unwrap();
    let (_, len) = expect_prefill_chunk(&mut sched, Some(lane), 808);
    sched.complete_prefill_chunk(lane, len).unwrap();
    assert_eq!(sched.lane_state(lane), Some(LaneState::Decoding));
}

#[test]
fn with_fast_solo_prefill_chunk_fast_drops_to_policy_when_concurrent_prefill() {
    let mut sched = scheduler(2, 512, 4)
        .with_fast_solo_prefill_chunk(true)
        .expect("fast solo chunk is valid");
    let long_a: Vec<u32> = (0..9000).collect();
    let (lane_a, _) = sched.submit(1, long_a, 8).unwrap();
    let (_, len) = expect_prefill_chunk(&mut sched, Some(lane_a), 4096);
    sched.complete_prefill_chunk(lane_a, len).unwrap();

    let long_b: Vec<u32> = (10_000..19_000).collect();
    let (lane_b, _) = sched.submit(2, long_b, 8).unwrap();
    assert_ne!(lane_a, lane_b);

    let (first, len) = expect_prefill_chunk(&mut sched, None, 512);
    assert!(first == lane_a || first == lane_b);
    sched.complete_prefill_chunk(first, len).unwrap();
    let (second, len) = expect_prefill_chunk(&mut sched, None, 512);
    assert_ne!(second, first);
    sched.complete_prefill_chunk(second, len).unwrap();
}

#[test]
fn with_fast_solo_prefill_chunk_fast_drops_to_policy_when_concurrent_decode() {
    let mut sched = scheduler(2, 512, 1)
        .with_fast_solo_prefill_chunk(true)
        .expect("fast solo chunk is valid");
    let (decode_lane, _) = sched.submit(1, vec![1, 2, 3], 64).unwrap();
    drain_prefill(&mut sched, decode_lane);
    assert_eq!(sched.lane_state(decode_lane), Some(LaneState::Decoding));

    let long_prompt: Vec<u32> = (100..9100).collect();
    let (prefill_lane, _) = sched.submit(2, long_prompt, 8).unwrap();
    assert_eq!(
        sched.lane_state(prefill_lane),
        Some(LaneState::Prefilling {
            done: 0,
            total: 9000
        })
    );

    let mut saw_policy_chunk = false;
    for _ in 0..8 {
        match sched.next_step() {
            BatchStep::SingleLaneSpeculative { lane } => {
                assert_eq!(lane, decode_lane);
                sched.record_decode_token(lane, 7, false).unwrap();
            }
            BatchStep::PrefillChunk { lane, len, .. } => {
                assert_eq!(lane, prefill_lane);
                assert_eq!(
                    len, 512,
                    "prefill beside an active decoder must use the 512-token policy chunk"
                );
                sched.complete_prefill_chunk(lane, len).unwrap();
                saw_policy_chunk = true;
                break;
            }
            other => panic!("expected decode or 512-token prefill, got {other:?}"),
        }
    }
    assert!(
        saw_policy_chunk,
        "prefilling lane never ran while the second lane was decoding"
    );
}

#[test]
fn with_fast_solo_prefill_chunk_rejects_mode_chunk_below_policy_chunk() {
    let err = NemoChonkBatchScheduler::new(policy(2, 8192, 4))
        .expect("valid policy")
        .with_fast_solo_prefill_chunk(true)
        .unwrap_err();
    assert!(
        !err.is_empty(),
        "fast solo chunk 4096 below policy 8192 should be rejected, got empty error"
    );
    let err = NemoChonkBatchScheduler::new(policy(2, 8192, 4))
        .expect("valid policy")
        .with_fast_solo_prefill_chunk(false)
        .unwrap_err();
    assert!(
        !err.is_empty(),
        "exact solo chunk 2048 below policy 8192 should be rejected, got empty error"
    );
}
