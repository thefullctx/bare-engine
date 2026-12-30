//! Suffix co-drafter for NemoChonk: drafts on the CPU by looking up how the text went on the
//! last time its latest tokens occurred, in this sequence or in an index of workspace files.
//!
//! It only proposes. [`crate::nemochonk_engine::NemoChonkEngine`] verifies every token on the
//! target, so a bad draft costs time but never changes the output.

use std::sync::Arc;

use crate::codrafter::{
    MultiSourceSuffix, SessionSuffixIndex, SuffixCandidate, SuffixConfig, SuffixQueryScratch,
    WorkspaceSuffixIndex,
};

/// Continuations compared per query and source. The session index scans newest first and stops
/// after this many different ones, so 1 would miss longer matches further back.
const MAX_BRANCHES: usize = 8;
/// Session, online and workspace.
const SOURCES: usize = 3;
/// Hit outcomes kept for adaptive backoff.
const BACKOFF_WINDOW: usize = 16;
/// Hits required before adaptive backoff may engage.
const BACKOFF_MIN_HITS: usize = 8;
/// Queries that keep the raised match length after backoff engages.
const BACKOFF_QUERIES: u32 = 32;
/// Match length required while backoff is active.
const BACKOFF_MIN_MATCH: usize = 8;
/// Accepted tokens that, on a long match, clear backoff immediately.
const BACKOFF_CLEAR_ACCEPTED: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NemoChonkCoDrafterConfig {
    pub enabled: bool,
    /// Fewest context tokens a match must cover. The indexes match 2 to 16 tokens.
    pub min_match_len: usize,
    /// Fewest continuation tokens a suffix hit must draft. Shorter hits leave MTP-3 in place.
    pub min_draft_len: usize,
    /// Most tokens per draft.
    pub max_draft_len: usize,
    /// Raise the match length after a run of low-acceptance hits.
    pub adaptive_backoff: bool,
    /// How the sources are ranked against each other.
    pub suffix: SuffixConfig,
}

impl Default for NemoChonkCoDrafterConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            min_match_len: 3,
            min_draft_len: 1,
            max_draft_len: 7,
            adaptive_backoff: false,
            suffix: SuffixConfig::default(),
        }
    }
}

impl NemoChonkCoDrafterConfig {
    /// Serving defaults for `--codrafter`: longer matches, skip 1–2 token suffix hits, and back
    /// off after noisy low-acceptance drafts.
    pub fn serve_default() -> Self {
        Self {
            enabled: true,
            min_match_len: 5,
            min_draft_len: 3,
            max_draft_len: 7,
            adaptive_backoff: true,
            suffix: SuffixConfig::default(),
        }
    }
}

/// Totals since the co-drafter was created or [`NemoChonkCoDrafter::reset_stats`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NemoChonkCoDrafterStats {
    pub queries: u64,
    /// Queries that gave a draft.
    pub hits: u64,
    pub drafted_tokens: u64,
    pub accepted_tokens: u64,
}

impl NemoChonkCoDrafterStats {
    /// Share of the queries that gave a draft.
    pub fn hit_rate(&self) -> f64 {
        ratio(self.hits, self.queries)
    }

    /// Accepted drafts per hit. Each hit yields one more token, the target's own.
    pub fn mean_accepted_per_hit(&self) -> f64 {
        ratio(self.accepted_tokens, self.hits)
    }
}

fn ratio(part: u64, whole: u64) -> f64 {
    if whole == 0 {
        0.0
    } else {
        part as f64 / whole as f64
    }
}

/// Last 16 hit outcomes used to decide adaptive backoff.
#[derive(Debug, Clone, Copy, Default)]
struct AcceptanceWindow {
    outcomes: [u8; BACKOFF_WINDOW],
    count: usize,
    cursor: usize,
    hits_since_eval: usize,
}

impl AcceptanceWindow {
    fn reset(&mut self) {
        *self = Self::default();
    }

    fn record(&mut self, accepted: u8) {
        self.outcomes[self.cursor] = accepted;
        self.cursor = (self.cursor + 1) % BACKOFF_WINDOW;
        self.count = (self.count + 1).min(BACKOFF_WINDOW);
        self.hits_since_eval += 1;
    }

    fn should_backoff(&self) -> bool {
        if self.hits_since_eval < BACKOFF_MIN_HITS {
            return false;
        }
        let window_len = self.count;
        if !(BACKOFF_MIN_HITS..=BACKOFF_WINDOW).contains(&window_len) {
            return false;
        }
        let accepted_sum: u32 = self.outcomes[..window_len]
            .iter()
            .map(|&n| u32::from(n))
            .sum();
        accepted_sum * 2 < window_len as u32 * 3
    }
}

/// Proposes continuations of one sequence. Queries reuse its buffers.
#[derive(Debug)]
pub struct NemoChonkCoDrafter {
    /// Owns the session index and shares the workspace index.
    sources: MultiSourceSuffix,
    scratch: SuffixQueryScratch,
    candidates: Vec<SuffixCandidate>,
    buf: Vec<u32>,
    config: NemoChonkCoDrafterConfig,
    stats: NemoChonkCoDrafterStats,
    window: AcceptanceWindow,
    backoff_remaining: u32,
    last_matched_len: usize,
}

impl NemoChonkCoDrafter {
    pub fn new(config: NemoChonkCoDrafterConfig) -> Self {
        Self {
            sources: MultiSourceSuffix::new().with_config(config.suffix),
            scratch: SuffixQueryScratch::new(),
            candidates: Vec::with_capacity(SOURCES * MAX_BRANCHES),
            buf: Vec::new(),
            config,
            stats: NemoChonkCoDrafterStats::default(),
            window: AcceptanceWindow::default(),
            backoff_remaining: 0,
            last_matched_len: 0,
        }
    }

    pub fn config(&self) -> &NemoChonkCoDrafterConfig {
        &self.config
    }

    pub fn stats(&self) -> NemoChonkCoDrafterStats {
        self.stats
    }

    pub fn reset_stats(&mut self) {
        self.stats = NemoChonkCoDrafterStats::default();
        self.reset_backoff();
    }

    /// Forgets the sequence but keeps the workspace index.
    pub fn reset_session(&mut self) {
        *self.sources.session_mut() = SessionSuffixIndex::new();
        self.reset_backoff();
    }

    pub fn set_workspace(&mut self, ws: Option<Arc<WorkspaceSuffixIndex>>) {
        self.sources.set_workspace(ws);
    }

    /// Appends prompt or accepted tokens to the sequence. Show each once and in order.
    pub fn observe_tokens(&mut self, tokens: &[u32]) {
        self.sources.push_session_tokens(tokens);
    }

    /// Drafts what may follow `context`, whose last token is the one about to be fed to the
    /// target. That token need not have been observed yet. At least 2 context tokens are needed
    /// for a match, and more than 16 make no difference.
    pub fn propose(&mut self, context: &[u32], max_tokens: usize) -> Option<&[u32]> {
        let min_draft = self.config.min_draft_len.max(1);
        let depth = max_tokens.min(self.config.max_draft_len);
        if !self.config.enabled || depth == 0 || max_tokens < min_draft || depth < min_draft {
            return None;
        }
        self.stats.queries += 1;
        let min_match = self.effective_min_match_len();
        self.tick_backoff();
        self.sources.query_into(
            context,
            MAX_BRANCHES,
            depth,
            &mut self.scratch,
            &mut self.candidates,
        );
        // Best first.
        let best = self.candidates.iter().find(|c| {
            usize::from(c.matched_len) >= min_match && usize::from(c.depth).min(depth) >= min_draft
        })?;
        self.last_matched_len = usize::from(best.matched_len);
        self.buf.clear();
        self.buf.extend(best.tokens().iter().take(depth));
        self.stats.hits += 1;
        self.stats.drafted_tokens += self.buf.len() as u64;
        Some(&self.buf)
    }

    /// Counts tokens of the last draft that the target agreed with.
    pub fn record_accepted(&mut self, accepted: usize) {
        self.stats.accepted_tokens += accepted as u64;
        if !self.config.adaptive_backoff {
            return;
        }
        if self.backoff_remaining > 0
            && self.last_matched_len >= BACKOFF_MIN_MATCH
            && accepted >= BACKOFF_CLEAR_ACCEPTED
        {
            self.backoff_remaining = 0;
            self.window.reset();
            return;
        }
        self.window.record(accepted.min(255) as u8);
        if self.backoff_remaining == 0 && self.window.should_backoff() {
            self.backoff_remaining = BACKOFF_QUERIES;
            self.window.reset();
        }
    }

    fn reset_backoff(&mut self) {
        self.window.reset();
        self.backoff_remaining = 0;
        self.last_matched_len = 0;
    }

    fn effective_min_match_len(&self) -> usize {
        if self.config.adaptive_backoff && self.backoff_remaining > 0 {
            self.config.min_match_len.max(BACKOFF_MIN_MATCH)
        } else {
            self.config.min_match_len
        }
    }

    fn tick_backoff(&mut self) {
        if !self.config.adaptive_backoff || self.backoff_remaining == 0 {
            return;
        }
        self.backoff_remaining -= 1;
        if self.backoff_remaining == 0 {
            self.window.reset();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> NemoChonkCoDrafterConfig {
        NemoChonkCoDrafterConfig {
            enabled: true,
            ..Default::default()
        }
    }

    fn with_session(config: NemoChonkCoDrafterConfig, tokens: &[u32]) -> NemoChonkCoDrafter {
        let mut codrafter = NemoChonkCoDrafter::new(config);
        codrafter.observe_tokens(tokens);
        codrafter
    }

    fn workspace(files: &[Vec<u32>]) -> Option<Arc<WorkspaceSuffixIndex>> {
        Some(Arc::new(WorkspaceSuffixIndex::build(files)))
    }

    fn backoff_config() -> NemoChonkCoDrafterConfig {
        NemoChonkCoDrafterConfig {
            enabled: true,
            min_match_len: 5,
            min_draft_len: 1,
            adaptive_backoff: true,
            ..Default::default()
        }
    }

    /// Eight-token pattern plus a separate five-token pattern that does not share a suffix.
    fn backoff_session() -> Vec<u32> {
        let long = [1, 2, 3, 4, 5, 6, 7, 8, 100, 101, 102];
        let gap = [999];
        let short = [20, 21, 22, 23, 24, 200, 201, 202];
        [long.as_slice(), gap.as_slice(), short.as_slice()].concat()
    }

    fn engage_backoff(codrafter: &mut NemoChonkCoDrafter) {
        for _ in 0..BACKOFF_MIN_HITS {
            assert!(codrafter.propose(&[20, 21, 22, 23, 24], 7).is_some());
            codrafter.record_accepted(0);
        }
        assert_eq!(codrafter.backoff_remaining, BACKOFF_QUERIES);
    }

    #[test]
    fn nemochonk_codrafter_defaults_to_off() {
        let config = NemoChonkCoDrafterConfig::default();
        assert!(!config.enabled);
        assert_eq!(
            (
                config.min_match_len,
                config.min_draft_len,
                config.max_draft_len,
                config.adaptive_backoff
            ),
            (3, 1, 7, false)
        );
        assert_eq!(config.suffix, SuffixConfig::default());
    }

    #[test]
    fn nemochonk_codrafter_serve_default_tightens_serving() {
        let config = NemoChonkCoDrafterConfig::serve_default();
        assert!(config.enabled);
        assert_eq!(
            (
                config.min_match_len,
                config.min_draft_len,
                config.max_draft_len,
                config.adaptive_backoff
            ),
            (5, 3, 7, true)
        );
        assert_eq!(config.suffix, SuffixConfig::default());
    }

    #[test]
    fn nemochonk_codrafter_continues_repeated_records() {
        // Records like `{"id": <n>, "ok": true},` that differ in one token.
        let record = |n| [10, 11, 12, n, 13, 14, 12, 15, 16];
        let text = [record(100), record(101), record(102)].concat();
        let mut codrafter = with_session(config(), &text[..text.len() - 5]);
        // The anchor `13` is part of the context only.
        let context = &text[..text.len() - 4];
        assert_eq!(codrafter.propose(context, 7), None, "102 is new");
        let context = &text[..text.len() - 2];
        codrafter.observe_tokens(&text[text.len() - 5..text.len() - 3]);
        let want = [15, 16, 10, 11, 12, 102, 13];
        assert_eq!(codrafter.propose(context, 7), Some(&want[..]));
    }

    #[test]
    fn nemochonk_codrafter_prefers_the_longest_match() {
        let mut codrafter = with_session(config(), &[1, 2, 3, 4, 50, 9, 2, 3, 4, 60, 8]);
        assert_eq!(codrafter.propose(&[1, 2, 3, 4], 1), Some(&[50][..]));
        // Equally long matches: the newest wins.
        assert_eq!(codrafter.propose(&[7, 2, 3, 4], 1), Some(&[60][..]));
    }

    #[test]
    fn nemochonk_codrafter_ignores_matches_below_the_minimum() {
        let text = [1, 2, 3, 4, 5, 6];
        for (min_match_len, hit) in [(0, true), (2, true), (3, true), (4, false), (17, false)] {
            let config = NemoChonkCoDrafterConfig {
                min_match_len,
                ..config()
            };
            let mut codrafter = with_session(config, &text);
            let draft = codrafter.propose(&[9, 1, 2, 3], 7);
            assert_eq!(draft, hit.then_some(&text[3..]), "{min_match_len}");
        }
    }

    #[test]
    fn nemochonk_codrafter_filters_short_drafts() {
        // Match continues with only two tokens, then the sequence ends.
        let text = [1, 2, 3, 4, 5];
        let short = NemoChonkCoDrafterConfig {
            min_draft_len: 3,
            ..config()
        };
        let mut codrafter = with_session(short, &text);
        assert_eq!(codrafter.propose(&[1, 2, 3], 7), None);
        assert_eq!(codrafter.stats().hits, 0);
        assert_eq!(codrafter.stats().queries, 1);

        let long = [1, 2, 3, 4, 5, 6, 7];
        let mut codrafter = with_session(short, &long);
        assert_eq!(codrafter.propose(&[1, 2, 3], 7), Some(&[4, 5, 6, 7][..]));

        // A remaining budget below min_draft_len skips without querying.
        let mut codrafter = with_session(short, &long);
        assert_eq!(codrafter.propose(&[1, 2, 3], 2), None);
        assert_eq!(codrafter.stats(), NemoChonkCoDrafterStats::default());
    }

    #[test]
    fn nemochonk_codrafter_caps_the_draft() {
        let text: Vec<u32> = (0..40).collect();
        for (max_draft_len, max_tokens, want) in [(7, 3, 3), (2, 7, 2), (7, 99, 7), (99, 99, 16)] {
            let config = NemoChonkCoDrafterConfig {
                max_draft_len,
                ..config()
            };
            let mut codrafter = with_session(config, &text);
            assert_eq!(
                codrafter.propose(&text[..5], max_tokens),
                Some(&text[5..5 + want])
            );
            assert_eq!(codrafter.stats().drafted_tokens, want as u64);
        }
    }

    #[test]
    fn nemochonk_codrafter_reset_keeps_the_workspace() {
        let mut codrafter = with_session(config(), &[1, 2, 3, 4, 5]);
        codrafter.set_workspace(workspace(&[vec![21, 22, 23, 24, 25]]));
        assert!(codrafter.propose(&[1, 2, 3], 7).is_some());
        codrafter.reset_session();
        assert_eq!(codrafter.propose(&[1, 2, 3], 7), None);
        assert_eq!(codrafter.propose(&[21, 22, 23], 7), Some(&[24, 25][..]));
        codrafter.observe_tokens(&[1, 2, 3, 6]);
        assert_eq!(codrafter.propose(&[1, 2, 3], 7), Some(&[6][..]));
    }

    #[test]
    fn nemochonk_codrafter_drafts_from_workspace_files() {
        let mut codrafter = NemoChonkCoDrafter::new(config());
        assert_eq!(codrafter.propose(&[1, 2, 3], 7), None);
        codrafter.set_workspace(workspace(&[vec![1, 2, 3, 4], vec![5, 6, 7, 8]]));
        // Drafts stop at the end of the file.
        assert_eq!(codrafter.propose(&[1, 2, 3], 7), Some(&[4][..]));
        assert_eq!(codrafter.propose(&[5, 6, 7], 7), Some(&[8][..]));
        assert_eq!(codrafter.propose(&[3, 4, 5], 7), None);
        // On a tie the session comes first.
        codrafter.observe_tokens(&[1, 2, 3, 9]);
        assert_eq!(codrafter.propose(&[1, 2, 3], 7), Some(&[9][..]));
        codrafter.set_workspace(None);
        assert_eq!(codrafter.propose(&[5, 6, 7], 7), None);
    }

    #[test]
    fn nemochonk_codrafter_counts_queries_hits_and_tokens() {
        let mut codrafter = with_session(config(), &[1, 2, 3, 4, 5, 6]);
        let stats = codrafter.stats();
        assert_eq!(
            (stats.hit_rate(), stats.mean_accepted_per_hit()),
            (0.0, 0.0)
        );
        assert!(codrafter.propose(&[1, 2, 3], 7).is_some());
        codrafter.record_accepted(3);
        assert!(codrafter.propose(&[2, 3, 4], 7).is_some());
        codrafter.record_accepted(0);
        // No match, a context that is too short, and nothing after the match.
        for context in [&[7, 8, 9][..], &[1], &[], &[4, 5, 6]] {
            assert_eq!(codrafter.propose(context, 7), None);
        }
        let stats = codrafter.stats();
        let want = NemoChonkCoDrafterStats {
            queries: 6,
            hits: 2,
            drafted_tokens: 5,
            accepted_tokens: 3,
        };
        assert_eq!(stats, want);
        assert_eq!(stats.hit_rate(), 2.0 / 6.0);
        assert_eq!(stats.mean_accepted_per_hit(), 1.5);
        codrafter.reset_stats();
        assert_eq!(codrafter.stats(), NemoChonkCoDrafterStats::default());
    }

    #[test]
    fn nemochonk_codrafter_does_not_query_when_it_cannot_draft() {
        let off = NemoChonkCoDrafterConfig::default();
        let no_draft = NemoChonkCoDrafterConfig {
            max_draft_len: 0,
            ..config()
        };
        for (config, max_tokens) in [(off, 7), (no_draft, 7), (config(), 0)] {
            let mut codrafter = with_session(config, &[1, 2, 3, 4, 5]);
            assert_eq!(codrafter.propose(&[1, 2, 3], max_tokens), None);
            assert_eq!(codrafter.stats(), NemoChonkCoDrafterStats::default());
            assert_eq!(codrafter.config(), &config);
        }
    }

    #[test]
    fn nemochonk_codrafter_backoff_engages_after_low_acceptance() {
        let mut codrafter = with_session(backoff_config(), &backoff_session());
        for _ in 0..BACKOFF_MIN_HITS - 1 {
            assert!(codrafter.propose(&[20, 21, 22, 23, 24], 7).is_some());
            codrafter.record_accepted(0);
        }
        assert_eq!(codrafter.backoff_remaining, 0);
        assert!(codrafter.propose(&[20, 21, 22, 23, 24], 7).is_some());
        // Mean accepted of exactly 1.5 does not engage: 7 zeros then a 12 would be wrong here.
        // Eight zeros: mean 0 < 1.5.
        codrafter.record_accepted(0);
        assert_eq!(codrafter.backoff_remaining, BACKOFF_QUERIES);

        for query in 0..BACKOFF_QUERIES {
            assert_eq!(
                codrafter.propose(&[20, 21, 22, 23, 24], 7),
                None,
                "query {query} of backoff"
            );
        }
        assert_eq!(codrafter.backoff_remaining, 0);
        assert!(codrafter.propose(&[20, 21, 22, 23, 24], 7).is_some());
    }

    #[test]
    fn nemochonk_codrafter_backoff_still_allows_long_matches() {
        let mut codrafter = with_session(backoff_config(), &backoff_session());
        engage_backoff(&mut codrafter);
        assert_eq!(codrafter.propose(&[20, 21, 22, 23, 24], 7), None);
        // A 7-token suffix of the long pattern is still below the backoff floor.
        assert_eq!(codrafter.propose(&[2, 3, 4, 5, 6, 7, 8], 7), None);
        let draft = codrafter
            .propose(&[1, 2, 3, 4, 5, 6, 7, 8], 7)
            .expect(">=8-token match still drafts during backoff");
        assert_eq!(&draft[..3], &[100, 101, 102]);
    }

    #[test]
    fn nemochonk_codrafter_backoff_clears_on_long_high_acceptance_hit() {
        let mut codrafter = with_session(backoff_config(), &backoff_session());
        engage_backoff(&mut codrafter);
        let draft = codrafter
            .propose(&[1, 2, 3, 4, 5, 6, 7, 8], 7)
            .expect(">=8-token match still drafts during backoff");
        assert_eq!(&draft[..3], &[100, 101, 102]);
        // Two accepted tokens keep backoff; three clear it.
        codrafter.record_accepted(2);
        assert!(codrafter.backoff_remaining > 0);
        assert_eq!(codrafter.propose(&[20, 21, 22, 23, 24], 7), None);
        assert!(codrafter.propose(&[1, 2, 3, 4, 5, 6, 7, 8], 7).is_some());
        codrafter.record_accepted(3);
        assert_eq!(codrafter.backoff_remaining, 0);
        assert!(codrafter.propose(&[20, 21, 22, 23, 24], 7).is_some());
    }

    #[test]
    fn nemochonk_codrafter_backoff_clears_on_reset_session() {
        let mut codrafter = NemoChonkCoDrafter::new(backoff_config());
        let session = backoff_session();
        codrafter.set_workspace(workspace(std::slice::from_ref(&session)));
        engage_backoff(&mut codrafter);
        assert_eq!(codrafter.propose(&[20, 21, 22, 23, 24], 7), None);
        codrafter.reset_session();
        assert_eq!(codrafter.backoff_remaining, 0);
        assert!(codrafter.propose(&[20, 21, 22, 23, 24], 7).is_some());
    }

    #[test]
    fn nemochonk_codrafter_backoff_ignores_mean_at_least_one_and_a_half() {
        let mut codrafter = with_session(backoff_config(), &backoff_session());
        for _ in 0..BACKOFF_MIN_HITS {
            assert!(codrafter.propose(&[20, 21, 22, 23, 24], 7).is_some());
            // Eight hits of 2 accepted tokens: mean 2.0, which is not below 1.5.
            // Use 1 and 2 alternating? 8 * 2 = 16, 16*2 = 32, window*3 = 24, 32 < 24 is false.
            codrafter.record_accepted(2);
        }
        assert_eq!(codrafter.backoff_remaining, 0);
        assert!(codrafter.propose(&[20, 21, 22, 23, 24], 7).is_some());
    }
}
