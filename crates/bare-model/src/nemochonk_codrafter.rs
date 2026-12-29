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

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NemoChonkCoDrafterConfig {
    pub enabled: bool,
    /// Fewest context tokens a match must cover. The indexes match 2 to 16 tokens.
    pub min_match_len: usize,
    /// Most tokens per draft.
    pub max_draft_len: usize,
    /// How the sources are ranked against each other.
    pub suffix: SuffixConfig,
}

impl Default for NemoChonkCoDrafterConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            min_match_len: 3,
            max_draft_len: 7,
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
    }

    /// Forgets the sequence but keeps the workspace index.
    pub fn reset_session(&mut self) {
        *self.sources.session_mut() = SessionSuffixIndex::new();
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
        let depth = max_tokens.min(self.config.max_draft_len);
        if !self.config.enabled || depth == 0 {
            return None;
        }
        self.stats.queries += 1;
        self.sources.query_into(
            context,
            MAX_BRANCHES,
            depth,
            &mut self.scratch,
            &mut self.candidates,
        );
        // Best first.
        let best = self
            .candidates
            .iter()
            .find(|c| usize::from(c.matched_len) >= self.config.min_match_len && c.depth >= 1)?;
        self.buf.clear();
        self.buf.extend(best.tokens().iter().take(depth));
        self.stats.hits += 1;
        self.stats.drafted_tokens += self.buf.len() as u64;
        Some(&self.buf)
    }

    /// Counts tokens of the last draft that the target agreed with.
    pub fn record_accepted(&mut self, accepted: usize) {
        self.stats.accepted_tokens += accepted as u64;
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

    #[test]
    fn nemochonk_codrafter_defaults_to_off() {
        let config = NemoChonkCoDrafterConfig::default();
        assert!(!config.enabled);
        assert_eq!((config.min_match_len, config.max_draft_len), (3, 7));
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
}
