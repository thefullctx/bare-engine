//! Provenance of generated tokens for `bare xray`.
//!
//! An engine leaves the draft tree of every target pass in a `Tap`. A `Tracker` walks that
//! tree with the tokens that the engine then emits: a token that is a child of the current
//! row was proposed, any other token is the target's own. Nothing here touches the model, and
//! without a watcher the engine only reads one relaxed atomic per pass.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

/// What produced a token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Source {
    Target,
    Dflash2,
    Dspark,
    Lookup,
    Mtp,
    Solospec,
}

/// The rows of one target pass. Row 0 is the last emitted token; the others are proposals.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Proposal {
    pub ids: Vec<u32>,
    /// Row of the parent. Ignored for row 0.
    pub parents: Vec<usize>,
    /// Ignored for row 0.
    pub sources: Vec<Source>,
}

impl Proposal {
    /// A pass over `anchor` alone.
    pub fn plain(anchor: u32) -> Self {
        Self {
            ids: vec![anchor],
            parents: vec![0],
            sources: vec![Source::Target],
        }
    }

    /// `ids[0]` is the anchor.
    pub fn chain(ids: &[u32], source: Source) -> Self {
        Self {
            ids: ids.to_vec(),
            parents: (0..ids.len()).map(|row| row.saturating_sub(1)).collect(),
            sources: vec![source; ids.len()],
        }
    }

    /// `parents` holds the row of each parent, -1 for the anchor. Without it the rows are a chain.
    pub fn rows(ids: &[u32], parents: Option<&[i32]>, source: impl Fn(usize) -> Source) -> Self {
        Self {
            ids: ids.to_vec(),
            parents: (0..ids.len())
                .map(|row| match parents {
                    Some(parents) => usize::try_from(parents[row]).unwrap_or(0),
                    None => row.saturating_sub(1),
                })
                .collect(),
            sources: (0..ids.len()).map(source).collect(),
        }
    }

    fn children(&self, row: usize) -> impl Iterator<Item = usize> + '_ {
        (row + 1..self.ids.len()).filter(move |&child| self.parents[child] == row)
    }

    /// The first proposal of each row, from the anchor down.
    fn primary(&self) -> Vec<usize> {
        std::iter::successors(self.children(0).next(), |&row| self.children(row).next()).collect()
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Where an engine leaves its latest target pass. Each lane has its own.
#[derive(Debug, Clone, Default)]
pub struct Tap {
    watchers: Arc<AtomicUsize>,
    slot: Arc<Mutex<Option<Proposal>>>,
    /// The last token from `emitted`, plus one.
    token: Arc<AtomicU64>,
}

impl Tap {
    /// `watchers` is shared; the slot is not.
    pub fn new(watchers: Arc<AtomicUsize>) -> Self {
        Self {
            watchers,
            ..Self::default()
        }
    }

    pub fn active(&self) -> bool {
        self.watchers.load(Ordering::Relaxed) > 0
    }

    /// Builds the proposal only if someone watches.
    pub fn publish(&self, proposal: impl FnOnce() -> Proposal) {
        if self.active() {
            *lock(&self.slot) = Some(proposal());
        }
    }

    /// For engines whose callback gets the text of a token but not the token.
    pub fn emitted(&self, token: u32) {
        if self.active() {
            self.token.store(u64::from(token) + 1, Ordering::Relaxed);
        }
    }

    pub fn take_emitted(&self) -> Option<u32> {
        self.token
            .swap(0, Ordering::Relaxed)
            .checked_sub(1)
            .map(|token| token as u32)
    }

    fn take(&self) -> Option<Proposal> {
        lock(&self.slot).take()
    }
}

/// What a `Tracker` found out.
#[derive(Debug, Clone, PartialEq)]
pub enum Report<T> {
    /// The primary chain of a new proposal.
    Draft {
        round: u64,
        source: Source,
        ids: Vec<u32>,
    },
    /// The tokens of one target pass.
    Round {
        round: u64,
        tokens: Vec<(T, Source)>,
        proposed: usize,
        /// The proposal that the target overrode with the last token.
        rejected: Option<u32>,
        /// Since the previous round ended.
        ms: Option<f64>,
    },
}

/// Attributes the tokens of one reply. `T` is what the caller keeps for a token.
#[derive(Debug)]
pub struct Tracker<T> {
    tap: Tap,
    /// The engine never drafts, so it leaves no proposals.
    plain: bool,
    /// The pass whose tokens are arriving, and the row of the last one.
    pass: Option<(Proposal, usize)>,
    tokens: Vec<(T, Source)>,
    /// The first token, which comes from the prefill, is out.
    started: bool,
    round: u64,
    closed: Option<Instant>,
}

impl<T> Tracker<T> {
    pub fn new(tap: Tap) -> Self {
        // Forget an earlier reply.
        tap.take();
        tap.take_emitted();
        Self {
            tap,
            plain: false,
            pass: None,
            tokens: Vec::new(),
            started: false,
            round: 0,
            closed: None,
        }
    }

    /// For an engine that decodes one token per pass.
    pub fn plain(tap: Tap) -> Self {
        Self {
            plain: true,
            ..Self::new(tap)
        }
    }

    /// Whether someone watches. Forgets the current pass if not: tokens may be missed until the
    /// next one starts.
    pub fn active(&mut self) -> bool {
        let active = self.tap.active();
        if !active && (self.pass.is_some() || self.closed.is_some()) {
            self.pass = None;
            self.tokens.clear();
            self.closed = None;
            self.tap.take();
        }
        active
    }

    /// Reports a proposal that the engine has left since the last call.
    pub fn poll(&mut self, report: &mut dyn FnMut(Report<T>)) {
        if !self.active() {
            return;
        }
        let Some(proposal) = self.tap.take() else {
            return;
        };
        self.close(None, report);
        self.round = self.round.max(1);
        let primary = proposal.primary();
        if let Some(&first) = primary.first() {
            report(Report::Draft {
                round: self.round,
                source: proposal.sources[first],
                ids: primary.iter().map(|&row| proposal.ids[row]).collect(),
            });
        }
        self.pass = Some((proposal, 0));
    }

    /// Attributes one emitted token. A token whose pass was not seen, because the watcher came
    /// in the middle of it, is left out.
    pub fn token(&mut self, id: u32, value: T, report: &mut dyn FnMut(Report<T>)) {
        self.poll(report);
        let first = !std::mem::replace(&mut self.started, true);
        if !self.active() {
            return;
        }
        let Some((proposal, at)) = &mut self.pass else {
            if first || self.plain {
                self.tokens.push((value, Source::Target));
                self.close(None, report);
            }
            return;
        };
        let hit = proposal.children(*at).find(|&row| proposal.ids[row] == id);
        if let Some(row) = hit {
            *at = row;
            self.tokens.push((value, proposal.sources[row]));
        } else {
            let rejected = proposal.children(*at).next().map(|row| proposal.ids[row]);
            self.tokens.push((value, Source::Target));
            self.close(rejected, report);
        }
    }

    /// Reports the tokens of a pass that a stop, the token budget or a cancellation cut short.
    pub fn finish(&mut self, report: &mut dyn FnMut(Report<T>)) {
        self.close(None, report);
    }

    fn close(&mut self, rejected: Option<u32>, report: &mut dyn FnMut(Report<T>)) {
        let pass = self.pass.take();
        if self.tokens.is_empty() {
            return;
        }
        let now = Instant::now();
        report(Report::Round {
            round: self.round,
            tokens: std::mem::take(&mut self.tokens),
            proposed: pass.map_or(0, |(proposal, _)| proposal.ids.len() - 1),
            rejected,
            ms: self
                .closed
                .replace(now)
                .map(|closed| (now - closed).as_secs_f64() * 1e3),
        });
        self.round += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Source::{Dflash2, Lookup, Target};

    type Rounds = Vec<Report<u32>>;

    fn watched() -> Tap {
        Tap::new(Arc::new(AtomicUsize::new(1)))
    }

    /// Feeds passes and the tokens emitted after each.
    fn run(passes: &[(Option<Proposal>, &[u32])]) -> Rounds {
        let tap = watched();
        let mut tracker = Tracker::new(tap.clone());
        let mut reports = Vec::new();
        for (proposal, tokens) in passes {
            if let Some(proposal) = proposal {
                tap.publish(|| proposal.clone());
            }
            for &id in *tokens {
                tracker.token(id, id, &mut |report| reports.push(report));
            }
        }
        tracker.finish(&mut |report| reports.push(report));
        for report in &mut reports {
            if let Report::Round { ms, .. } = report {
                *ms = None;
            }
        }
        reports
    }

    fn round(
        round: u64,
        tokens: &[(u32, Source)],
        proposed: usize,
        rejected: Option<u32>,
    ) -> Report<u32> {
        Report::Round {
            round,
            tokens: tokens.to_vec(),
            proposed,
            rejected,
            ms: None,
        }
    }

    fn draft(round: u64, source: Source, ids: &[u32]) -> Report<u32> {
        Report::Draft {
            round,
            source,
            ids: ids.to_vec(),
        }
    }

    #[test]
    fn mismatch_names_the_overridden_proposal() {
        let chain = Proposal::chain(&[10, 11, 12, 13], Dflash2);
        assert_eq!(
            run(&[(None, &[10]), (Some(chain), &[11, 99])]),
            [
                round(0, &[(10, Target)], 0, None),
                draft(1, Dflash2, &[11, 12, 13]),
                round(1, &[(11, Dflash2), (99, Target)], 3, Some(12)),
            ]
        );
    }

    #[test]
    fn full_acceptance_ends_with_an_unopposed_target_token() {
        let chain = Proposal::chain(&[10, 11, 12], Lookup);
        assert_eq!(
            run(&[
                (None, &[10]),
                (Some(chain), &[11, 12, 13]),
                (Some(Proposal::plain(13)), &[14])
            ]),
            [
                round(0, &[(10, Target)], 0, None),
                draft(1, Lookup, &[11, 12]),
                round(1, &[(11, Lookup), (12, Lookup), (13, Target)], 2, None),
                round(2, &[(14, Target)], 0, None),
            ]
        );
    }

    #[test]
    fn tree_siblings_are_accepted_with_their_own_source() {
        // 1 -> 2 -> 3, and the grafted sibling 1 -> 7 -> 8.
        let tree = Proposal {
            ids: vec![1, 2, 3, 7, 8],
            parents: vec![0, 0, 1, 0, 3],
            sources: vec![Target, Dflash2, Dflash2, Lookup, Lookup],
        };
        assert_eq!(
            run(&[(None, &[1]), (Some(tree), &[7, 9])]),
            [
                round(0, &[(1, Target)], 0, None),
                draft(1, Dflash2, &[2, 3]),
                round(1, &[(7, Lookup), (9, Target)], 4, Some(8)),
            ]
        );
    }

    #[test]
    fn a_stop_flushes_the_unfinished_pass() {
        let chain = Proposal::chain(&[10, 11, 12, 13], Dflash2);
        assert_eq!(
            run(&[(None, &[10]), (Some(chain), &[11, 12])]).last(),
            Some(&round(1, &[(11, Dflash2), (12, Dflash2)], 3, None))
        );
    }

    #[test]
    fn a_late_watcher_skips_the_pass_it_cannot_attribute() {
        let watchers = Arc::new(AtomicUsize::new(0));
        let tap = Tap::new(watchers.clone());
        let mut tracker = Tracker::new(tap.clone());
        let mut reports: Rounds = Vec::new();
        tracker.token(10, 10, &mut |report| reports.push(report));
        tap.publish(|| panic!("built without a watcher"));
        watchers.store(1, Ordering::Relaxed);
        tracker.token(11, 11, &mut |report| reports.push(report));
        assert!(reports.is_empty());
        tap.publish(|| Proposal::chain(&[11, 12], Dflash2));
        tracker.token(12, 12, &mut |report| reports.push(report));
        tracker.token(13, 13, &mut |report| reports.push(report));
        assert!(
            matches!(&reports[1], Report::Round { tokens, .. } if *tokens == [(12, Dflash2), (13, Target)])
        );
        // Leaving in the middle of a pass drops it.
        tap.publish(|| Proposal::chain(&[13, 14, 15], Dflash2));
        tracker.token(14, 14, &mut |report| reports.push(report));
        watchers.store(0, Ordering::Relaxed);
        tracker.token(15, 15, &mut |report| reports.push(report));
        watchers.store(1, Ordering::Relaxed);
        let seen = reports.len();
        tracker.token(16, 16, &mut |report| reports.push(report));
        assert_eq!(reports.len(), seen);
    }

    #[test]
    fn plain_engines_report_every_token_as_the_targets() {
        let mut tracker = Tracker::plain(watched());
        let mut reports: Rounds = Vec::new();
        for id in 0..3 {
            tracker.token(id, id, &mut |report| reports.push(report));
        }
        assert_eq!(reports.len(), 3);
        assert!(matches!(
            &reports[2],
            Report::Round {
                round: 2,
                proposed: 0,
                ms: Some(_),
                ..
            }
        ));
    }
}
