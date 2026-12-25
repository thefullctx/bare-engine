//! Orders the GPU work of concurrent sequences, one thread per sequence.
//!
//! Decoding threads meet at every round: once each of them needs a new tile, one thread
//! verifies all tiles together. Prompt work takes turns between rounds, or joins a round with
//! [`Turn::fuse`]. Nothing else runs while a sequence still reads results of the last round,
//! so rounds can share scratch memory.
use crate::BareModelEngine;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::{Condvar, Mutex, MutexGuard};

/// A sequence whose last token no tile has verified yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaneRequest {
    pub lane: usize,
    /// The last resident token.
    pub token: u32,
    /// Tokens the sequence can still use, at least one.
    pub cap: usize,
}

/// Lanes that share one device. Calls never overlap.
pub trait LaneEngine: Send {
    fn lanes(&self) -> usize;
    fn vocab_size(&self) -> usize;
    fn max_seq_len(&self) -> usize;
    /// Tokens that `lane` holds.
    fn pos(&self, lane: usize) -> usize;
    fn is_stop_token(&self, token: u32) -> bool;
    /// Append `token`. Returns the next token if the lane's last tile verified it.
    fn follow(&mut self, lane: usize, token: u32) -> Option<u32>;
    /// Verify one tile per request and return the token after each, in order.
    fn verify(&mut self, requests: &[LaneRequest]) -> Result<Vec<u32>, String>;
    /// Tokens that `verify_with_prompt` takes from the start of `tokens`, the rest of the
    /// prompt on `lane`, next to `decoding` requests. Zero, the default, if it takes none.
    /// Fails if they cannot follow the lane's tokens.
    fn prompt_room(&mut self, _lane: usize, _tokens: &[u32], _decoding: usize) -> Result<usize, String> {
        Ok(0)
    }
    /// `verify` that also appends `tokens` to the idle `lane`. With `predict`, `read_logits`
    /// then returns the distribution after the last one.
    fn verify_with_prompt(
        &mut self,
        _requests: &[LaneRequest],
        _lane: usize,
        _tokens: &[u32],
        _predict: bool,
    ) -> Result<Vec<u32>, String> {
        Err("this engine runs prompts on their own".into())
    }
    /// The distribution after the lane's last token.
    fn read_logits(&mut self, lane: usize, out: &mut [f32]) -> Result<(), String>;
    /// Drop all sequences after a panic.
    fn recover(&mut self);
}

enum Phase {
    Idle,
    /// Reads the last round or picks a token.
    Decoding,
    Waiting(LaneRequest),
    Ready(Result<u32, String>),
}

struct State<E> {
    engine: E,
    phases: Vec<Phase>,
    /// Turns in arrival order. Only the first may run.
    turns: VecDeque<u64>,
    next_turn: u64,
    /// A turn ran after the last round.
    turn_ran: bool,
    /// Counts recoveries. Turns and models from before the last one are void.
    epoch: u64,
}

const LOST: &str = "another Muse Glimmer lane failed";

impl<E> State<E> {
    fn check(&self, epoch: u64) -> Result<(), String> {
        if self.epoch == epoch { Ok(()) } else { Err(LOST.into()) }
    }
    /// No lane still uses the results of the last round.
    fn settled(&self) -> bool {
        let busy = |p: &Phase| matches!(p, Phase::Decoding | Phase::Ready(_));
        !self.phases.iter().any(busy)
    }
    fn waiting(&self) -> bool {
        self.phases.iter().any(|p| matches!(p, Phase::Waiting(_)))
    }
    fn requests(&self) -> Vec<LaneRequest> {
        let request = |p: &Phase| match p {
            Phase::Waiting(request) => Some(*request),
            _ => None,
        };
        self.phases.iter().filter_map(request).collect()
    }
    /// Hand out the results of a round.
    fn finish_round(&mut self, requests: &[LaneRequest], results: &Result<Vec<u32>, String>) {
        for (i, r) in requests.iter().enumerate() {
            let result = results.as_ref().map(|next| next[i]).map_err(Clone::clone);
            self.phases[r.lane] = Phase::Ready(result);
        }
        self.turn_ran = false;
    }
    fn round_due(&self) -> bool {
        self.settled() && self.waiting() && (self.turns.is_empty() || self.turn_ran)
    }
    fn turn_due(&self, turn: u64) -> bool {
        self.turns.front() == Some(&turn) && self.settled() && !(self.waiting() && self.turn_ran)
    }
}

/// Shares a [`LaneEngine`] between threads.
pub struct LaneGate<E> {
    state: Mutex<State<E>>,
    wake: Condvar,
    /// Threads about to lock `state`. Rounds hold the lock and mutexes are not fair, so a lane
    /// that needs round after round would keep them out.
    entering: AtomicUsize,
}

impl<E: LaneEngine> LaneGate<E> {
    pub fn new(engine: E) -> Self {
        let phases = (0..engine.lanes()).map(|_| Phase::Idle).collect();
        Self {
            state: Mutex::new(State {
                engine,
                phases,
                turns: VecDeque::new(),
                next_turn: 0,
                turn_ran: false,
                epoch: 0,
            }),
            wake: Condvar::new(),
            entering: AtomicUsize::new(0),
        }
    }

    fn recover<'a>(&self, mut state: MutexGuard<'a, State<E>>) -> MutexGuard<'a, State<E>> {
        self.state.clear_poison();
        state.engine.recover();
        state.epoch += 1;
        for phase in &mut state.phases {
            if matches!(phase, Phase::Waiting(_) | Phase::Ready(Ok(_))) {
                *phase = Phase::Ready(Err(LOST.into()));
            }
        }
        self.wake.notify_all();
        state
    }

    fn lock(&self) -> MutexGuard<'_, State<E>> {
        self.entering.fetch_add(1, SeqCst);
        let state = self.state.lock();
        // Rounds that waited for the last one go on.
        if self.entering.fetch_sub(1, SeqCst) == 1 {
            self.wake.notify_all();
        }
        state.unwrap_or_else(|e| self.recover(e.into_inner()))
    }

    fn wait<'a>(&self, state: MutexGuard<'a, State<E>>) -> MutexGuard<'a, State<E>> {
        self.wake.wait(state).unwrap_or_else(|e| self.recover(e.into_inner()))
    }

    /// Host-only access that may interleave with a round. `f` must not start device work.
    pub fn peek<R>(&self, f: impl FnOnce(&mut E) -> R) -> R {
        f(&mut self.lock().engine)
    }

    /// Queue for device work outside of rounds.
    pub fn turn(&self) -> Turn<'_, E> {
        let mut state = self.lock();
        let id = state.next_turn;
        state.next_turn += 1;
        state.turns.push_back(id);
        Turn { gate: self, id, epoch: state.epoch }
    }

    /// Consume `token` and return the next one, joining a round if no tile verified it.
    fn step(
        &self,
        (lane, epoch): (usize, u64),
        token: u32,
        cap: usize,
        logits: Option<&mut [f32]>,
    ) -> Result<u32, String> {
        let mut state = self.lock();
        state.check(epoch)?;
        let next = match state.engine.follow(lane, token) {
            Some(next) => next,
            None => {
                state.phases[lane] = Phase::Waiting(LaneRequest { lane, token, cap });
                self.wake.notify_all();
                loop {
                    if matches!(state.phases[lane], Phase::Ready(_)) {
                        break;
                    }
                    if state.round_due() && self.entering.load(SeqCst) == 0 {
                        self.round(&mut state);
                        continue;
                    }
                    state = self.wait(state);
                }
                match std::mem::replace(&mut state.phases[lane], Phase::Decoding) {
                    Phase::Ready(result) => result?,
                    _ => unreachable!(),
                }
            }
        };
        if let Some(logits) = logits {
            state.engine.read_logits(lane, logits)?;
        }
        Ok(next)
    }

    fn round(&self, state: &mut State<E>) {
        let requests = state.requests();
        let results = state.engine.verify(&requests);
        state.finish_round(&requests, &results);
        self.wake.notify_all();
    }

    /// Let `lane`, whose prompt just ended, join the rounds.
    fn join(&self, state: &mut State<E>, lane: usize, epoch: u64) -> Result<LaneModel<'_, E>, String> {
        assert!(matches!(state.phases[lane], Phase::Idle), "lane {lane} already decodes");
        let mut logits = vec![0.; state.engine.vocab_size()];
        state.engine.read_logits(lane, &mut logits)?;
        state.phases[lane] = Phase::Decoding;
        Ok(LaneModel {
            gate: self,
            lane,
            epoch,
            pos: state.engine.pos(lane),
            vocab: logits.len(),
            max_seq_len: state.engine.max_seq_len(),
            logits,
        })
    }
}

/// Prompt tokens that a round took. The last one comes with the result of the final work and
/// the lane's model.
pub type Fused<'g, E, R> = (usize, Option<(R, LaneModel<'g, E>)>);

/// A place in the queue for device work. The queue moves on when it is dropped.
pub struct Turn<'a, E: LaneEngine> {
    gate: &'a LaneGate<E>,
    id: u64,
    epoch: u64,
}

impl<'g, E: LaneEngine> Turn<'g, E> {
    /// Run `f` once earlier turns are done and no lane reads the last round. If lanes wait
    /// for a round, one runs between two calls. Fails if a panic elsewhere dropped the state
    /// that earlier calls left.
    pub fn run<R>(&self, f: impl FnOnce(&mut E) -> Result<R, String>) -> Result<R, String> {
        self.locked(f).map(|(result, _)| result)
    }

    /// Whether a lane other than `lane` is generating, so that device work here delays it.
    pub fn others_decoding(&self, lane: usize) -> bool {
        let state = self.gate.lock();
        state.phases.iter().enumerate().any(|(i, p)| i != lane && !matches!(p, Phase::Idle))
    }

    /// Run the last work of a prompt with `f` and let `lane` join the rounds at once, before
    /// one overwrites the results. Rounds wait for the returned model whenever it is not in a
    /// call, so drop it when the reply is complete.
    pub fn decode<R>(
        self,
        lane: usize,
        f: impl FnOnce(&mut E) -> Result<R, String>,
    ) -> Result<(R, LaneModel<'g, E>), String> {
        let (result, mut state) = self.locked(f)?;
        let model = self.gate.join(&mut state, lane, self.epoch)?;
        // Leaving the queue takes the lock again.
        drop(state);
        Ok((result, model))
    }

    /// Put the next of `tokens`, the rest of the prompt on `lane`, through the round that the
    /// decoding lanes wait for. `size` gets the number of tokens with room in it and picks how
    /// many to run. Returns `None` without running anything if that is zero or no lane decodes
    /// any longer; the prompt then goes on with `run` or `decode`.
    ///
    /// The last token ends the prompt as in `decode`: `finish` runs before anything else can,
    /// `lane` joins the rounds and this turn leaves the queue.
    pub fn fuse<R>(
        &self,
        lane: usize,
        tokens: &[u32],
        size: impl FnOnce(usize) -> usize,
        finish: impl FnOnce(&mut E) -> Result<R, String>,
    ) -> Result<Option<Fused<'g, E, R>>, String> {
        let gate = self.gate;
        let mut state = gate.lock();
        // The round that earlier prompt work owes the decoding lanes is this one, so they must
        // not start another.
        let mut owed = false;
        loop {
            if state.turns.front() == Some(&self.id) {
                owed |= std::mem::take(&mut state.turn_ran);
                if state.settled() {
                    break;
                }
            }
            state = gate.wait(state);
        }
        state.check(self.epoch)?;
        let requests = state.requests();
        let mut n = 0;
        if !requests.is_empty() {
            let room = state.engine.prompt_room(lane, tokens, requests.len())?;
            n = size(room).min(room).min(tokens.len());
        }
        if n == 0 {
            state.turn_ran = owed;
            gate.wake.notify_all();
            return Ok(None);
        }
        let last = n == tokens.len();
        let results = state.engine.verify_with_prompt(&requests, lane, &tokens[..n], last);
        state.finish_round(&requests, &results);
        gate.wake.notify_all();
        results?;
        if !last {
            return Ok(Some((n, None)));
        }
        let result = finish(&mut state.engine)?;
        let model = gate.join(&mut state, lane, self.epoch)?;
        state.turns.retain(|&id| id != self.id);
        Ok(Some((n, Some((result, model)))))
    }

    fn locked<R>(
        &self,
        f: impl FnOnce(&mut E) -> Result<R, String>,
    ) -> Result<(R, MutexGuard<'g, State<E>>), String> {
        let mut state = self.gate.lock();
        while !state.turn_due(self.id) {
            state = self.gate.wait(state);
        }
        state.check(self.epoch)?;
        let result = f(&mut state.engine);
        state.turn_ran = true;
        self.gate.wake.notify_all();
        result.map(|result| (result, state))
    }
}

impl<E: LaneEngine> Drop for Turn<'_, E> {
    fn drop(&mut self) {
        self.gate.lock().turns.retain(|&id| id != self.id);
        self.gate.wake.notify_all();
    }
}

/// One lane as an engine for `generate_guided_stream`.
pub struct LaneModel<'a, E: LaneEngine> {
    gate: &'a LaneGate<E>,
    lane: usize,
    epoch: u64,
    pos: usize,
    vocab: usize,
    max_seq_len: usize,
    logits: Vec<f32>,
}

impl<E: LaneEngine> LaneModel<'_, E> {
    fn cap(&self, remaining: usize) -> Result<usize, String> {
        match remaining.min(self.max_seq_len - self.pos) {
            0 => Err("exhausted Muse Glimmer lane capacity".into()),
            cap => Ok(cap),
        }
    }

    fn check(&self, token: u32) -> Result<(), String> {
        if token as usize >= self.vocab {
            return Err(format!("invalid Muse Glimmer token {token}"));
        }
        Ok(())
    }
}

impl<E: LaneEngine> Drop for LaneModel<'_, E> {
    fn drop(&mut self) {
        self.gate.lock().phases[self.lane] = Phase::Idle;
        self.gate.wake.notify_all();
    }
}

impl<E: LaneEngine> BareModelEngine for LaneModel<'_, E> {
    fn model_type(&self) -> &'static str {
        "muse_glimmer"
    }
    fn eos_token_id(&self) -> u32 {
        200001
    }
    fn is_stop_token(&self, token: u32) -> bool {
        self.gate.peek(|e| e.is_stop_token(token))
    }
    fn vocab_size(&self) -> usize {
        self.vocab
    }
    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }
    fn pos(&self) -> usize {
        self.pos
    }
    fn reset_caches(&mut self) -> Result<(), String> {
        Err("a decoding lane cannot be reset".into())
    }
    fn prefix_reuse_len(&self, _: &[u32]) -> usize {
        0
    }
    fn prefill(&mut self, _: &[u32]) -> Result<u32, String> {
        Err("prompts run in a turn of the lane gate".into())
    }
    fn decode_step(&mut self, token: u32) -> Result<u32, String> {
        self.check(token)?;
        let cap = self.cap(usize::MAX)?;
        let next = self.gate.step((self.lane, self.epoch), token, cap, Some(&mut self.logits))?;
        self.pos += 1;
        Ok(next)
    }
    fn greedy_step(&mut self, token: u32, remaining: usize) -> Result<u32, String> {
        self.check(token)?;
        let cap = self.cap(remaining)?;
        let next = self.gate.step((self.lane, self.epoch), token, cap, None)?;
        self.pos += 1;
        Ok(next)
    }
    fn logits(&self) -> &[f32] {
        &self.logits
    }
    fn sync_logits(&mut self) -> Result<(), String> {
        let mut state = self.gate.lock();
        state.check(self.epoch)?;
        state.engine.read_logits(self.lane, &mut self.logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    struct Mock(usize);

    impl LaneEngine for Mock {
        fn lanes(&self) -> usize {
            self.0
        }
        fn vocab_size(&self) -> usize {
            4
        }
        fn max_seq_len(&self) -> usize {
            64
        }
        fn pos(&self, _: usize) -> usize {
            0
        }
        fn is_stop_token(&self, _: u32) -> bool {
            false
        }
        fn follow(&mut self, _: usize, _: u32) -> Option<u32> {
            None
        }
        fn verify(&mut self, requests: &[LaneRequest]) -> Result<Vec<u32>, String> {
            Ok(requests.iter().map(|r| r.token).collect())
        }
        fn read_logits(&mut self, _: usize, _: &mut [f32]) -> Result<(), String> {
            Ok(())
        }
        fn recover(&mut self) {}
    }

    /// What a prompt on each of the lanes sees.
    fn seen(gate: &LaneGate<Mock>) -> Vec<bool> {
        let turn = gate.turn();
        (0..gate.peek(|e| e.lanes())).map(|lane| turn.others_decoding(lane)).collect()
    }

    #[test]
    fn others_decoding_ignores_idle_lanes_and_the_lane_itself() {
        let gate = LaneGate::new(Mock(3));
        assert_eq!(seen(&gate), [false; 3]);
        let request = LaneRequest { lane: 1, token: 0, cap: 1 };
        let busy = [Phase::Decoding, Phase::Waiting(request), Phase::Ready(Ok(0)), Phase::Ready(Err("lost".into()))];
        for phase in busy {
            gate.lock().phases[1] = phase;
            assert_eq!(seen(&gate), [true, false, true]);
        }
        gate.lock().phases[1] = Phase::Idle;
        assert_eq!(seen(&gate), [false; 3]);
    }

    #[test]
    fn others_decoding_follows_the_models_of_other_lanes() {
        let gate = LaneGate::new(Mock(2));
        // A prompt that is still running does not count.
        let prompt = gate.turn();
        prompt.run(|_| Ok(())).unwrap();
        assert_eq!(seen(&gate), [false, false]);
        let (_, mut first) = prompt.decode(0, |_| Ok(())).unwrap();
        assert_eq!(seen(&gate), [false, true]);
        first.greedy_step(1, 8).unwrap();
        assert_eq!(seen(&gate), [false, true]);
        let turn = gate.turn();
        drop(first);
        // The same turn sees the other lane finish.
        assert!(!turn.others_decoding(1));
        let (_, second) = turn.decode(1, |_| Ok(())).unwrap();
        assert_eq!(seen(&gate), [true, false]);
        drop(second);
        assert_eq!(seen(&gate), [false, false]);
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Pass {
        Prompt,
        Round(usize),
        /// Requests, then the lane, tokens and end of the prompt.
        Fused(usize, usize, usize, bool),
    }

    /// Takes prompt tokens into rounds. The next token is always the last one plus one.
    #[derive(Default)]
    struct Fuser {
        ids: Vec<Vec<u32>>,
        log: Vec<Pass>,
        room: usize,
        /// A prompt token that panics, and one that fails.
        bad: [Option<u32>; 2],
        recovered: usize,
    }

    impl Fuser {
        fn gate(lanes: usize) -> LaneGate<Self> {
            LaneGate::new(Self { ids: vec![vec![]; lanes], room: 100, ..Default::default() })
        }
        fn prompt(&mut self, lane: usize, tokens: &[u32]) -> Result<(), String> {
            self.log.push(Pass::Prompt);
            self.ids[lane].extend(tokens);
            Ok(())
        }
    }

    impl LaneEngine for Fuser {
        fn lanes(&self) -> usize {
            self.ids.len()
        }
        fn vocab_size(&self) -> usize {
            1 << 16
        }
        fn max_seq_len(&self) -> usize {
            1 << 20
        }
        fn pos(&self, lane: usize) -> usize {
            self.ids[lane].len()
        }
        fn is_stop_token(&self, _: u32) -> bool {
            false
        }
        fn follow(&mut self, lane: usize, token: u32) -> Option<u32> {
            self.ids[lane].push(token);
            None
        }
        fn verify(&mut self, requests: &[LaneRequest]) -> Result<Vec<u32>, String> {
            self.log.push(Pass::Round(requests.len()));
            Ok(requests.iter().map(|r| r.token + 1).collect())
        }
        fn prompt_room(&mut self, _: usize, tokens: &[u32], _: usize) -> Result<usize, String> {
            if tokens.is_empty() { Err("empty prompt".into()) } else { Ok(self.room) }
        }
        fn verify_with_prompt(
            &mut self,
            requests: &[LaneRequest],
            lane: usize,
            tokens: &[u32],
            predict: bool,
        ) -> Result<Vec<u32>, String> {
            let hit = |bad: Option<u32>| bad.is_some_and(|id| tokens.contains(&id));
            assert!(!hit(self.bad[0]), "mock failure");
            if hit(self.bad[1]) {
                return Err("mock error".into());
            }
            self.log.push(Pass::Fused(requests.len(), lane, tokens.len(), predict));
            self.ids[lane].extend(tokens);
            Ok(requests.iter().map(|r| r.token + 1).collect())
        }
        fn read_logits(&mut self, lane: usize, out: &mut [f32]) -> Result<(), String> {
            out.fill(0.);
            out[*self.ids[lane].last().unwrap() as usize + 1] = 1.;
            Ok(())
        }
        fn recover(&mut self) {
            self.recovered += 1;
            self.ids.iter_mut().for_each(Vec::clear);
        }
    }

    type Model<'a> = LaneModel<'a, Fuser>;

    /// Lane `lane` after a prompt of its own.
    fn decoding(gate: &LaneGate<Fuser>, lane: usize) -> Model<'_> {
        gate.turn().decode(lane, |e| e.prompt(lane, &[1000 * lane as u32])).unwrap().1
    }

    /// Decode until `stop`, or an error, and check every token.
    fn stream(mut model: Model<'_>, stop: &AtomicBool) -> Result<usize, String> {
        let mut token = model.logits().iter().position(|&x| x == 1.).unwrap() as u32;
        let mut n = 0;
        while !stop.load(SeqCst) {
            let next = model.greedy_step(token, 1 << 16)?;
            assert_eq!(next, token + 1);
            (token, n) = (token % 60_000 + 1, n + 1);
        }
        Ok(n)
    }

    fn prompt(n: u32) -> Vec<u32> {
        (0..n).collect()
    }

    /// Run `tokens` on `lane` in rounds, `size` at a time.
    fn fuse_all<'g>(turn: &Turn<'g, Fuser>, lane: usize, mut tokens: &[u32], size: usize) -> Model<'g> {
        loop {
            let (n, reply) = turn.fuse(lane, tokens, |_| size, |_| Ok(())).unwrap().expect("a lane decodes");
            tokens = &tokens[n..];
            if let Some(((), model)) = reply {
                assert!(tokens.is_empty());
                return model;
            }
        }
    }

    #[test]
    fn prompt_chunks_join_the_round_of_decoding_lanes() {
        let gate = Fuser::gate(3);
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            let others = [0, 1].map(|lane| {
                let model = decoding(&gate, lane);
                s.spawn(|| stream(model, &stop))
            });
            let turn = gate.turn();
            // The round that this turn owes is the first fused one.
            turn.run(|e| {
                e.log.clear();
                e.prompt(2, &[])
            })
            .unwrap();
            let model = fuse_all(&turn, 2, &prompt(35), 10);
            assert_eq!(model.pos(), 35);
            assert_eq!(model.logits()[35], 1.);
            let log = gate.peek(|e| e.log.clone());
            // At most one plain round came before this thread was back at the gate.
            let fused = log.iter().position(|p| matches!(p, Pass::Fused(..))).unwrap();
            assert!(log[1..fused].len() <= 1, "{log:?}");
            let want = [(10, false), (10, false), (10, false), (5, true)];
            assert_eq!(log[fused..], want.map(|(n, last)| Pass::Fused(2, 2, n, last)));
            // The turn has left the queue, so that all three lanes go on while it exists.
            let third = s.spawn(|| stream(model, &stop));
            while !gate.peek(|e| e.log.contains(&Pass::Round(3))) {
                std::thread::yield_now();
            }
            stop.store(true, SeqCst);
            for lane in others.into_iter().chain([third]) {
                assert!(lane.join().unwrap().unwrap() > 0);
            }
            drop(turn);
        });
        assert!(gate.lock().turns.is_empty());
    }

    #[test]
    fn a_prompt_runs_alone_once_no_lane_decodes() {
        let gate = Fuser::gate(2);
        let turn = gate.turn();
        let fuse = |size: usize| {
            let fused = turn.fuse(1, &[1, 2, 3], |room| size.min(room), |_| Ok(())).unwrap();
            fused.map(|(n, _)| n)
        };
        assert_eq!(fuse(2), None);
        // The other lane leaves while the turn waits for it.
        let model = {
            turn.run(|e| e.prompt(0, &[1])).unwrap();
            gate.join(&mut gate.lock(), 0, 0).unwrap()
        };
        std::thread::scope(|s| {
            let waiting = s.spawn(|| fuse(2));
            // Its first look at the queue pays for the turn that ran.
            while gate.lock().turn_ran {
                std::thread::yield_now();
            }
            assert!(!waiting.is_finished());
            drop(model);
            assert_eq!(waiting.join().unwrap(), None);
        });
        assert!(!turn.others_decoding(1));
        turn.run(|e| e.prompt(1, &[1])).unwrap();
        turn.decode(1, |e| e.prompt(1, &[2])).unwrap();
        gate.peek(|e| assert_eq!(e.log, [Pass::Prompt; 3]));
    }

    #[test]
    fn a_chunk_that_does_not_fit_alternates_with_rounds() {
        let gate = Fuser::gate(2);
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            let model = decoding(&gate, 0);
            let other = s.spawn(|| stream(model, &stop));
            let turn = gate.turn();
            gate.peek(|e| e.log.clear());
            for _ in 0..20 {
                assert!(turn.fuse(1, &[1, 2, 3], |_| 0, |_| Ok(())).unwrap().is_none());
                turn.run(|e| e.prompt(1, &[1])).unwrap();
            }
            let log = gate.peek(|e| e.log.clone());
            let prompts = log.iter().filter(|p| **p == Pass::Prompt).count();
            assert_eq!(prompts, 20);
            // One round after each chunk, no more and no less.
            for pair in log.windows(2) {
                assert_ne!(pair[0], pair[1], "{log:?}");
            }
            // An engine without room says so too.
            gate.peek(|e| e.room = 0);
            assert!(turn.fuse(1, &[1], |room| room, |_| Ok(())).unwrap().is_none());
            stop.store(true, SeqCst);
            drop(turn);
            other.join().unwrap().unwrap();
        });
    }

    #[test]
    fn prompts_that_join_rounds_keep_their_order() {
        let gate = Fuser::gate(4);
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            let model = decoding(&gate, 0);
            let mut running = vec![s.spawn(|| stream(model, &stop))];
            let turns = [1, 2, 3].map(|lane| (lane, gate.turn()));
            // The last one in the queue asks first.
            for (lane, turn) in turns.into_iter().rev() {
                let (gate, stop) = (&gate, &stop);
                running.push(s.spawn(move || {
                    let model = fuse_all(&turn, lane, &prompt(25), 10);
                    drop(turn);
                    stream(model, stop)
                }));
                std::thread::sleep(std::time::Duration::from_millis(5));
                assert!(gate.peek(|e| lane == 1 || e.pos(lane) == 0));
            }
            while !gate.peek(|e| e.log.contains(&Pass::Round(4))) {
                std::thread::yield_now();
            }
            stop.store(true, SeqCst);
            for lane in running {
                lane.join().unwrap().unwrap();
            }
        });
        let log = gate.peek(|e| std::mem::take(&mut e.log));
        let fused: Vec<_> = log.into_iter().filter(|p| matches!(p, Pass::Fused(..))).collect();
        // A lane decodes in the waves of the prompts after it.
        let want = [1, 2, 3].map(|lane| [(10, false), (10, false), (5, true)].map(|(n, last)| Pass::Fused(lane, lane, n, last)));
        assert_eq!(fused, want.concat());
    }

    #[test]
    fn failures_of_a_fused_round_leave_the_gate_usable() {
        const PANIC: u32 = 7;
        const ERROR: u32 = 8;
        // The prompt, whether the other lane fails with it, and recoveries.
        for (token, fails, recovered) in [(Some(PANIC), true, 1), (Some(ERROR), true, 0), (None, false, 0)] {
            let gate = Fuser::gate(2);
            gate.peek(|e| e.bad = [Some(PANIC), Some(ERROR)]);
            let stop = AtomicBool::new(false);
            std::thread::scope(|s| {
                let model = decoding(&gate, 0);
                let other = s.spawn(|| stream(model, &stop));
                let turn = gate.turn();
                let tokens: Vec<u32> = token.into_iter().collect();
                let prompt = s.spawn(move || turn.fuse(1, &tokens, |room| room, |_| Ok(())).map(|_| ()));
                match (token, prompt.join()) {
                    (Some(PANIC), Err(_)) => {}
                    (Some(ERROR), Ok(Err(e))) => assert_eq!(e, "mock error"),
                    // Rejected before the round, which the other lane then runs itself.
                    (None, Ok(Err(e))) => assert_eq!(e, "empty prompt"),
                    (_, other) => panic!("{other:?}"),
                }
                if fails {
                    assert!(other.join().unwrap().is_err());
                } else {
                    let rounds = || gate.peek(|e| e.log.len());
                    let before = rounds();
                    while rounds() < before + 3 {
                        std::thread::yield_now();
                    }
                    stop.store(true, SeqCst);
                    other.join().unwrap().unwrap();
                }
            });
            assert_eq!(gate.peek(|e| e.recovered), recovered);
            assert!(gate.lock().turns.is_empty());
            // Both lanes work again.
            let stop = AtomicBool::new(false);
            std::thread::scope(|s| {
                let model = decoding(&gate, 0);
                let other = s.spawn(|| stream(model, &stop));
                drop(fuse_all(&gate.turn(), 1, &prompt(5), 3));
                stop.store(true, SeqCst);
                other.join().unwrap().unwrap();
            });
        }
    }
}
