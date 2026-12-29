//! CPU packing and ID mapping for draft-only output heads.
//! Target verification still uses the full vocabulary.

use std::io::{BufRead, BufReader};
use std::path::Path;

use base64::prelude::{Engine as _, BASE64_STANDARD};

use crate::qwen4_protocol::{
    BOS_TOKEN_ID, EOS_TOKEN_IDS, THINK_CLOSE_ID, THINK_OPEN_ID, TOOL_CLOSE_ID, TOOL_OPEN_ID,
};

pub const DEFAULT_SHORTLIST_LEN: usize = 65_536;
pub(crate) const QWEN4_VOCAB_SIZE: usize = 248_320;
pub(crate) const QWEN4_BASE_VOCAB_SIZE: usize = BOS_TOKEN_ID as usize;

const REQUIRED: [u32; 7] = [
    BOS_TOKEN_ID,
    248045, // <|im_start|>
    EOS_TOKEN_IDS[0],
    TOOL_OPEN_ID,
    TOOL_CLOSE_ID,
    THINK_OPEN_ID,
    THINK_CLOSE_ID,
];

#[derive(Debug, PartialEq, Eq)]
pub struct DraftShortlist {
    token_ids: Vec<u32>,
}

impl DraftShortlist {
    /// Choose at most cap rows. The ceiling is the base vocabulary plus the
    /// required protocol tokens. A cap smaller than that protocol set is invalid.
    pub fn for_qwen4(dir: impl AsRef<Path>, cap: usize) -> Result<Self, String> {
        if cap < REQUIRED.len() {
            return Err(format!("shortlist cap must be at least {}", REQUIRED.len()));
        }
        let dir = dir.as_ref();
        let model = dir.join("tiktoken.model");
        let priorities = match std::fs::File::open(&model) {
            Ok(file) => read_tiktoken(BufReader::new(file))
                .map_err(|error| format!("{}: {error}", model.display())),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                let compat = dir.join("tokenizer-compat/tokenizer.json");
                let path = if compat.is_file() {
                    compat
                } else {
                    dir.join("tokenizer.json")
                };
                read_compat(&path).map_err(|error| format!("{}: {error}", path.display()))
            }
            Err(error) => Err(format!("{}: {error}", model.display())),
        }?;
        Ok(Self::select(&priorities, cap))
    }

    /// Keep protocol tokens first, followed by ordinary ByteLevel BPE pieces
    /// ranked by byte class and BPE merge order. Printable ASCII pieces of up
    /// to three bytes precede longer ASCII pieces. Unused placeholders fill
    /// any remaining slots.
    pub fn for_inkling(dir: impl AsRef<Path>, cap: usize) -> Result<Self, String> {
        let dir = dir.as_ref();
        let config_path = dir.join("config.json");
        let config = match std::fs::File::open(&config_path) {
            Ok(file) => serde_json::from_reader(BufReader::new(file))
                .map_err(|error| format!("{}: {error}", config_path.display()))?,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => serde_json::Value::Null,
            Err(error) => return Err(format!("{}: {error}", config_path.display())),
        };
        let tokenizer_path = dir.join("tokenizer.json");
        read_inkling(&tokenizer_path, &config, cap)
            .map_err(|error| format!("{}: {error}", tokenizer_path.display()))
    }

    pub fn for_model_dir(
        dir: impl AsRef<Path>,
        kind: crate::model_engine::ModelKind,
        cap: usize,
    ) -> Result<Self, String> {
        use crate::model_engine::ModelKind;
        match kind {
            ModelKind::Qwen4Moe => Self::for_qwen4(dir, cap),
            ModelKind::Inkling => Self::for_inkling(dir, cap),
            ModelKind::Qwen3Moe => Err("Qwen3-MoE draft shortlists are unsupported".into()),
            ModelKind::Qwen35 => Err("Qwen3.5 draft shortlists are unsupported".into()),
            ModelKind::MuseGlimmer => Err("Muse Glimmer draft shortlists are unsupported".into()),
            ModelKind::NemoChonk => Self::for_nemochonk(dir, cap),
        }
    }

    /// Tekken ranks are already frequency-ordered: specials occupy `0..num_special`,
    /// raw bytes follow, then BPE merges from most to least frequent. The prefix
    /// `0..cap` is therefore a near-optimal shortlist with no external corpus.
    pub fn for_nemochonk(dir: impl AsRef<Path>, cap: usize) -> Result<Self, String> {
        let dir = dir.as_ref();
        let tok = crate::tekken::TekkenTokenizer::from_dir(dir)
            .map_err(|error| format!("{}: {error}", dir.join("tekken.json").display()))?;
        Self::nemochonk_prefix(tok.vocab_size(), tok.num_special_tokens() as usize, cap)
    }

    fn nemochonk_prefix(vocab_size: usize, num_special: usize, cap: usize) -> Result<Self, String> {
        if vocab_size == 0 {
            return Err("NemoChonk vocabulary is empty".into());
        }
        let required = num_special.saturating_add(256).min(vocab_size);
        if cap < required {
            return Err(format!("shortlist cap must be at least {required}"));
        }
        let take = cap.min(vocab_size);
        Ok(Self {
            token_ids: (0..take as u32).collect(),
        })
    }

    fn select(priorities: &[u8], cap: usize) -> Self {
        let ordinary = (cap - REQUIRED.len()).min(priorities.len());
        let mut token_ids = Vec::with_capacity(ordinary + REQUIRED.len());
        for tier in 0..=2 {
            let remaining = ordinary - token_ids.len();
            token_ids.extend(
                priorities
                    .iter()
                    .enumerate()
                    .filter(|&(_, &priority)| priority == tier)
                    .take(remaining)
                    .map(|(id, _)| id as u32),
            );
        }
        token_ids.extend(REQUIRED);
        token_ids.sort_unstable();
        Self { token_ids }
    }

    pub fn token_ids(&self) -> &[u32] {
        &self.token_ids
    }

    pub fn map_shortlist_to_vocab(&self, shortlist_idx: u32) -> Option<u32> {
        self.token_ids.get(shortlist_idx as usize).copied()
    }

    pub fn vocab_to_shortlist(&self, token_id: u32) -> Option<u32> {
        self.token_ids
            .binary_search(&token_id)
            .ok()
            .map(|index| index as u32)
    }

    /// Pack row-major BF16 bytes in shortlist order. The input is the full
    /// [248320, hidden_size] head, with two bytes per element.
    pub fn gather_bf16_rows(
        &self,
        full_lm_head_bf16: &[u8],
        hidden_size: usize,
    ) -> Result<Vec<u8>, String> {
        self.gather_bf16_rows_with_vocab(full_lm_head_bf16, QWEN4_VOCAB_SIZE, hidden_size)
    }

    /// Pack rows from a head with an explicitly specified vocabulary size.
    pub fn gather_bf16_rows_with_vocab(
        &self,
        full_lm_head_bf16: &[u8],
        vocab_size: usize,
        hidden_size: usize,
    ) -> Result<Vec<u8>, String> {
        if self
            .token_ids
            .last()
            .is_some_and(|&id| id as usize >= vocab_size)
        {
            return Err("shortlist token ID exceeds the BF16 head vocabulary".into());
        }
        let row_bytes = hidden_size
            .checked_mul(2)
            .filter(|&size| size != 0)
            .ok_or("invalid BF16 hidden size")?;
        let full_bytes = row_bytes
            .checked_mul(vocab_size)
            .ok_or("full BF16 head size overflows usize")?;
        if full_lm_head_bf16.len() != full_bytes {
            return Err(format!(
                "expected {full_bytes} BF16 bytes, got {}",
                full_lm_head_bf16.len()
            ));
        }
        let mut output = Vec::new();
        output
            .try_reserve_exact(self.token_ids.len() * row_bytes)
            .map_err(|error| format!("cannot allocate BF16 shortlist: {error}"))?;
        for &id in &self.token_ids {
            let start = id as usize * row_bytes;
            output.extend_from_slice(&full_lm_head_bf16[start..start + row_bytes]);
        }
        Ok(output)
    }
}

fn priority(bytes: &[u8]) -> u8 {
    if bytes.len() == 1 {
        0
    } else if (bytes.len() == 2 && bytes.is_ascii())
        || bytes.iter().all(|byte| {
            byte.is_ascii_punctuation() || byte.is_ascii_digit() || byte.is_ascii_whitespace()
        })
    {
        1
    } else {
        2
    }
}

fn put_rank(ranks: &mut [u8], id: usize, bytes: &[u8]) -> Result<(), String> {
    let rank = ranks
        .get_mut(id)
        .ok_or_else(|| format!("ordinary token ID out of range: {id}"))?;
    if *rank != u8::MAX || bytes.is_empty() {
        return Err(format!(
            "duplicate ID or empty piece at ordinary token {id}"
        ));
    }
    *rank = priority(bytes);
    Ok(())
}

fn validate_ranks(ranks: Vec<u8>) -> Result<Vec<u8>, String> {
    if let Some(id) = ranks.iter().position(|&rank| rank == u8::MAX) {
        return Err(format!("missing ordinary token ID {id}"));
    }
    Ok(ranks)
}

fn read_tiktoken(reader: impl BufRead) -> Result<Vec<u8>, String> {
    let mut ranks = vec![u8::MAX; QWEN4_BASE_VOCAB_SIZE];
    visit_tiktoken(reader, |id, bytes| put_rank(&mut ranks, id, bytes))?;
    validate_ranks(ranks)
}

pub(crate) fn tiktoken_pieces(dir: &Path) -> Result<Vec<Vec<u8>>, String> {
    let path = dir.join("tiktoken.model");
    let file = std::fs::File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut pieces = vec![Vec::new(); QWEN4_BASE_VOCAB_SIZE];
    visit_tiktoken(BufReader::new(file), |id, bytes| {
        let piece = pieces.get_mut(id).ok_or("tiktoken rank out of range")?;
        if !piece.is_empty() || bytes.is_empty() {
            return Err(format!("duplicate or empty tiktoken rank {id}"));
        }
        piece.extend_from_slice(bytes);
        Ok(())
    })?;
    if let Some(id) = pieces.iter().position(Vec::is_empty) {
        return Err(format!("missing tiktoken rank {id}"));
    }
    Ok(pieces)
}

fn visit_tiktoken(
    mut reader: impl BufRead,
    mut visit: impl FnMut(usize, &[u8]) -> Result<(), String>,
) -> Result<(), String> {
    let mut line = String::new();
    let mut bytes = Vec::new();
    while reader
        .read_line(&mut line)
        .map_err(|error| error.to_string())?
        != 0
    {
        let mut fields = line.split_ascii_whitespace();
        let encoded = fields.next().ok_or("missing tiktoken piece")?;
        let id = fields
            .next()
            .and_then(|id| id.parse().ok())
            .ok_or("invalid tiktoken rank")?;
        if fields.next().is_some() {
            return Err(format!("extra fields for tiktoken rank {id}"));
        }
        bytes.clear();
        BASE64_STANDARD
            .decode_vec(encoded, &mut bytes)
            .map_err(|error| format!("invalid tiktoken piece for rank {id}: {error}"))?;
        visit(id, &bytes)?;
        line.clear();
    }
    Ok(())
}

fn read_compat(path: &Path) -> Result<Vec<u8>, String> {
    let file = std::fs::File::open(path).map_err(|error| error.to_string())?;
    let json: serde_json::Value =
        serde_json::from_reader(BufReader::new(file)).map_err(|error| error.to_string())?;
    if json["decoder"]["type"] != "ByteLevel" || json["model"]["type"] != "BPE" {
        return Err("expected a ByteLevel BPE tokenizer".into());
    }
    let vocab = json["model"]["vocab"]
        .as_object()
        .ok_or("missing model.vocab")?;
    let alphabet = crate::tokenizer::byte_level_alphabet();
    let mut ranks = vec![u8::MAX; QWEN4_BASE_VOCAB_SIZE];
    let mut bytes = Vec::new();
    for (piece, id) in vocab {
        let id = id
            .as_u64()
            .and_then(|value| usize::try_from(value).ok())
            .ok_or("invalid model.vocab token ID")?;
        if (QWEN4_BASE_VOCAB_SIZE..QWEN4_VOCAB_SIZE).contains(&id) {
            continue;
        }
        bytes.clear();
        for ch in piece.chars() {
            bytes.push(*alphabet.get(&ch).ok_or("invalid ByteLevel character")?);
        }
        put_rank(&mut ranks, id, &bytes)?;
    }
    validate_ranks(ranks)
}

struct InklingPiece<'a> {
    text: &'a str,
    id: u32,
    tier: u8,
    byte_len: usize,
    merge_rank: usize,
    ascii_rank: u64,
}

// Inkling's space-prefixed words form a later block of merges. Compare
// each form's position within its own group so the earlier block cannot
// consume the entire ASCII budget.
fn balance_inkling_ascii(pieces: &mut [InklingPiece<'_>]) {
    let is_long_ascii = |piece: &InklingPiece<'_>| piece.tier == 1 && piece.byte_len > 3;
    let group = |piece: &InklingPiece<'_>| usize::from(piece.text.starts_with('Ġ'));
    let mut lengths = [0u64; 2];
    for piece in pieces.iter().filter(|piece| is_long_ascii(piece)) {
        lengths[group(piece)] += 1;
    }

    // Scale both group positions to a common denominator using integer
    // arithmetic, then give both forms of a piece its better position.
    let mut positions = [0u64; 2];
    let mut best = std::collections::HashMap::new();
    for piece in pieces.iter().filter(|piece| is_long_ascii(piece)) {
        let group = group(piece);
        let rank = 1 + positions[group] * lengths[1 - group].max(1);
        positions[group] += 1;
        best.entry(piece.text.trim_start_matches('Ġ'))
            .and_modify(|current: &mut u64| *current = (*current).min(rank))
            .or_insert(rank);
    }
    for piece in pieces.iter_mut().filter(|piece| is_long_ascii(piece)) {
        piece.ascii_rank = best[piece.text.trim_start_matches('Ġ')];
    }
}

fn read_inkling(
    path: &Path,
    config: &serde_json::Value,
    cap: usize,
) -> Result<DraftShortlist, String> {
    let file = std::fs::File::open(path).map_err(|error| error.to_string())?;
    let json: serde_json::Value =
        serde_json::from_reader(BufReader::new(file)).map_err(|error| error.to_string())?;
    if json["decoder"]["type"] != "ByteLevel" || json["model"]["type"] != "BPE" {
        return Err("expected a ByteLevel BPE tokenizer".into());
    }
    let vocab = json["model"]["vocab"]
        .as_object()
        .ok_or("missing model.vocab")?;
    let token_id = |value: &serde_json::Value| {
        value
            .as_u64()
            .and_then(|id| u32::try_from(id).ok())
            .ok_or("invalid token ID")
    };
    let limit = config["text_config"]
        .get("unpadded_vocab_size")
        .or_else(|| config.get("unpadded_vocab_size"))
        .map(token_id)
        .transpose()?;
    let in_vocab = |id| limit.is_none_or(|limit| id < limit);
    let mut required = std::collections::BTreeSet::new();
    let mut unused = std::collections::BTreeSet::new();
    if let Some(added) = json.get("added_tokens") {
        for entry in added.as_array().ok_or("invalid added_tokens")? {
            let id = token_id(&entry["id"])?;
            if in_vocab(id) {
                let piece = entry["content"]
                    .as_str()
                    .ok_or("invalid added token content")?;
                if piece.starts_with("<|unused") {
                    unused.insert(id);
                } else {
                    required.insert(id);
                }
            }
        }
    }
    if let Some(eos) = config
        .get("eos_token_id")
        .filter(|value| !value.is_null())
        .or_else(|| {
            config["text_config"]
                .get("eos_token_id")
                .filter(|value| !value.is_null())
        })
    {
        let id = token_id(eos)?;
        if !in_vocab(id) {
            return Err("eos_token_id exceeds the unpadded vocabulary".into());
        }
        required.insert(id);
    }
    if cap < required.len() {
        return Err(format!("shortlist cap must be at least {}", required.len()));
    }

    let mut merge_ranks = std::collections::HashMap::new();
    if let Some(merges) = json["model"].get("merges") {
        let mut merged = String::new();
        for (rank, merge) in merges
            .as_array()
            .ok_or("invalid model.merges")?
            .iter()
            .enumerate()
        {
            let (left, right) = match merge {
                serde_json::Value::Array(pair) if pair.len() == 2 => {
                    pair[0].as_str().zip(pair[1].as_str())
                }
                serde_json::Value::String(pair) => pair.split_once(' '),
                _ => None,
            }
            .ok_or_else(|| format!("invalid BPE merge at index {rank}"))?;
            merged.clear();
            merged.push_str(left);
            merged.push_str(right);
            if let Some(id) = vocab.get(&merged) {
                merge_ranks.entry(token_id(id)?).or_insert(rank);
            }
        }
    }

    let alphabet = crate::tokenizer::byte_level_alphabet();
    let mut bytes = Vec::new();
    let mut ordinary = Vec::with_capacity(vocab.len());
    for (piece, id) in vocab {
        let id = token_id(id)?;
        if !in_vocab(id) || required.contains(&id) || unused.contains(&id) {
            continue;
        }
        bytes.clear();
        for ch in piece.chars() {
            bytes.push(*alphabet.get(&ch).ok_or("invalid ByteLevel character")?);
        }
        if bytes.is_empty() {
            return Err(format!("empty piece at ordinary token {id}"));
        }
        let tier = if bytes.len() == 1 {
            0
        } else if bytes
            .iter()
            .all(|byte| matches!(byte, b'\t' | b'\n' | b'\r' | b' '..=b'~'))
        {
            1
        } else {
            2
        };
        ordinary.push(InklingPiece {
            text: piece,
            id,
            tier,
            byte_len: bytes.len(),
            merge_rank: merge_ranks.get(&id).copied().unwrap_or(usize::MAX),
            ascii_rank: 0,
        });
    }
    ordinary.sort_unstable_by_key(|piece| piece.id);
    if ordinary.windows(2).any(|pair| pair[0].id == pair[1].id) {
        return Err("duplicate ordinary token ID".into());
    }
    ordinary.sort_unstable_by_key(|piece| (piece.merge_rank, piece.id));
    balance_inkling_ascii(&mut ordinary);
    ordinary.sort_unstable_by_key(|piece| {
        let len = if piece.tier == 1 && piece.ascii_rank == 0 {
            piece.byte_len
        } else {
            0
        };
        (
            piece.tier,
            piece.ascii_rank,
            piece.merge_rank,
            len,
            piece.id,
        )
    });
    let mut token_ids: Vec<_> = required.iter().copied().collect();
    token_ids.extend(
        ordinary
            .into_iter()
            .take(cap - token_ids.len())
            .map(|piece| piece.id),
    );
    token_ids.extend(
        unused
            .difference(&required)
            .copied()
            .take(cap - token_ids.len()),
    );
    token_ids.sort_unstable();
    Ok(DraftShortlist { token_ids })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4_protocol::{ChatOptions, ChatValue, Qwen4ChatEncoder, Qwen4Tokenizer};

    #[test]
    fn inkling_shortlist_ranks_byte_pieces_and_protects_protocol() {
        use crate::model_engine::ModelKind;

        let dir =
            std::env::temp_dir().join(format!("bare-inkling-shortlist-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let run = || {
            std::fs::write(
                dir.join("tokenizer.json"),
                r#"{
                    "model":{
                        "type":"BPE",
                        "vocab":{"hello":0,"az":1,"Ġ":2,"123":3,"a":4,"bye":5,"wide":12,"Ã©":13,"Ã±":14},
                        "merges":[["Ã","±"],["by","e"],"a z",["he","llo"],["Ã","©"]]
                    },
                    "decoder":{"type":"ByteLevel"},
                    "added_tokens":[
                        {"id":6,"content":"<|unused0|>"},
                        {"id":7,"content":"<|message_user|>"},
                        {"id":8,"content":"<|unused1|>"},
                        {"id":9,"content":"<|unused2|>"},
                        {"id":7,"content":"<|message_user|>"},
                        {"id":11,"content":"<|outside|>"}
                    ]
                }"#,
            )
            .unwrap();
            assert_eq!(
                DraftShortlist::for_inkling(&dir, 4).unwrap().token_ids(),
                &[2, 4, 7, 11]
            );
            assert_eq!(
                DraftShortlist::for_inkling(&dir, 10).unwrap().token_ids(),
                &[0, 1, 2, 3, 4, 5, 7, 11, 12, 14]
            );
            std::fs::write(
                dir.join("config.json"),
                r#"{"eos_token_id":8,"text_config":{"unpadded_vocab_size":10}}"#,
            )
            .unwrap();
            assert!(DraftShortlist::for_inkling(&dir, 1)
                .unwrap_err()
                .contains("at least 2"));
            let small = DraftShortlist::for_model_dir(&dir, ModelKind::Inkling, 5).unwrap();
            assert_eq!(small.token_ids(), &[2, 4, 5, 7, 8]);
            assert_eq!(
                DraftShortlist::for_inkling(&dir, 6).unwrap().token_ids(),
                &[1, 2, 4, 5, 7, 8]
            );
            assert_eq!(
                DraftShortlist::for_inkling(&dir, 8).unwrap().token_ids(),
                &[0, 1, 2, 3, 4, 5, 7, 8]
            );
            assert_eq!(
                DraftShortlist::for_inkling(&dir, usize::MAX)
                    .unwrap()
                    .token_ids(),
                &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
            );
            let rows: Vec<_> = (0..10u16).flat_map(u16::to_le_bytes).collect();
            let expected: Vec<_> = [2u16, 4, 5, 7, 8]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect();
            assert_eq!(
                small.gather_bf16_rows_with_vocab(&rows, 10, 1).unwrap(),
                expected
            );
            assert!(small
                .gather_bf16_rows_with_vocab(&rows[..16], 8, 1)
                .is_err());
            assert!(DraftShortlist::for_model_dir(&dir, ModelKind::Qwen3Moe, 5).is_err());
        };
        let result = std::panic::catch_unwind(run);
        std::fs::remove_dir_all(dir).unwrap();
        if let Err(panic) = result {
            std::panic::resume_unwind(panic);
        }
    }

    #[test]
    fn inkling_shortlist_live_coverage() {
        use crate::tokenizer::BareTokenizer;

        let dir = std::env::var_os("BARE_INKLING_TEST_DIR").map(std::path::PathBuf::from).or_else(|| {
            Some(std::path::PathBuf::from(std::env::var_os("HOME")?).join(
                ".cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
            ))
        });
        let Some(dir) = dir.filter(|dir| dir.join("tokenizer.json").is_file()) else {
            assert!(
                std::env::var_os("BARE_INKLING_TEST_DIR").is_none(),
                "configured tokenizer is missing"
            );
            eprintln!("Inkling-2-Mini tokenizer is absent from the local cache");
            return;
        };
        let shortlist = DraftShortlist::for_inkling(&dir, DEFAULT_SHORTLIST_LEN).unwrap();
        let ids = shortlist.token_ids();
        assert_eq!(ids.len(), DEFAULT_SHORTLIST_LEN);
        assert!(ids.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(ids.iter().all(|&id| id < 200_058));
        let json: serde_json::Value =
            serde_json::from_reader(std::fs::File::open(dir.join("tokenizer.json")).unwrap())
                .unwrap();
        let protocol = [
            "<|endoftext|>",
            "<|message_user|>",
            "<|message_model|>",
            "<|message_system|>",
            "<|message_tool|>",
            "<|content_text|>",
            "<|content_image|>",
            "<|content_model_end_sampling|>",
            "<|content_thinking|>",
            "<|end_message|>",
            "<|content_tool_error|>",
            "<|content_xml|>",
            "<|begin_of_text|>",
            "<|content_invoke_tool_json|>",
            "<|content_invoke_tool_text|>",
        ];
        let added = json["added_tokens"].as_array().unwrap();
        for piece in protocol {
            let entry = added
                .iter()
                .find(|entry| entry["content"] == piece)
                .unwrap();
            assert!(
                shortlist
                    .vocab_to_shortlist(entry["id"].as_u64().unwrap() as u32)
                    .is_some(),
                "{piece}"
            );
        }
        for piece in crate::tokenizer::byte_level_alphabet().keys() {
            let id = json["model"]["vocab"][piece.to_string()].as_u64().unwrap() as u32;
            assert!(
                shortlist.vocab_to_shortlist(id).is_some(),
                "byte piece {piece:?}"
            );
        }

        let tokenizer = BareTokenizer::from_dir(dir).unwrap();
        let prompts = [
            ("Rust", "Review this Rust function and write a test for the empty slice.\nfn total(values: &[u32]) -> u32 {\n    values.iter().copied().sum()\n}"),
            ("JSON", r#"Read this JSON event and return the job ID and any failed steps. {"job_id":42,"status":"done","steps":[{"name":"load","ok":true},{"name":"save","ok":false}],"error":null}"#),
            ("prose", "Draft a short note to the team explaining that the release moved to Friday. Ask each person to check their tasks by noon and flag any work that may need more time."),
        ];
        let additional_prompts = [
            ("Rust", "Add error handling without changing the public API. Explain when the function returns None.\nfn last_positive(xs: &[i64]) -> Option<i64> {\n    xs.iter().rev().copied().find(|n| *n > 0)\n}"),
            ("Rust", "Find the off-by-one issue in this loop and suggest the smallest patch. Show how to handle an empty vector.\nfor i in 0..=items.len() {\n    println!(\"{}\", items[i]);\n}"),
            ("JSON", r#"Convert this API response into a short table with the service name, status code, and retry flag. {"services":[{"name":"search","status":503,"retry":true},{"name":"billing","status":200,"retry":false}],"region":"eu-west-1"}"#),
            ("JSON", r#"Return a JSON object containing an array with the three missing fields and a human-readable summary. Use this response as the example: {"account":{"id":123,"name":null},"warnings":["missing email","missing phone"]}"#),
            ("prose", "Write an email asking a supplier to confirm the updated delivery date and send the tracking number if it is available. Mention that the warehouse will close early next Thursday."),
            ("prose", "Summarize the meeting notes for a teammate who was away. The design review ran long, so the group postponed the accessibility discussion and agreed to send comments before the next meeting."),
        ];
        for (label, corpus) in [
            ("original", &prompts[..]),
            ("additional", &additional_prompts[..]),
        ] {
            let (mut covered, mut total) = (0, 0);
            for &(name, prompt) in corpus {
                let tokens = tokenizer.encode(prompt, false).unwrap();
                let found = tokens
                    .iter()
                    .filter(|&&id| shortlist.vocab_to_shortlist(id).is_some())
                    .count();
                eprintln!(
                    "Inkling 64K {label} {name} coverage: {found}/{}",
                    tokens.len()
                );
                covered += found;
                total += tokens.len();
            }
            eprintln!("Inkling 64K {label} corpus coverage: {covered}/{total}");
            assert!(
                covered * 100 >= total * 97,
                "{label} coverage {covered}/{total} is below 97%"
            );
        }
    }

    #[test]
    fn qwen4_shortlist_gathers_rows_and_validates_input() {
        let dir = Path::new("/missing/qwen4");
        assert!(DraftShortlist::for_qwen4(dir, 6)
            .unwrap_err()
            .contains("at least 7"));
        let shortlist = DraftShortlist::select(&[2, 1, 0, 2], 9);
        assert_eq!(&shortlist.token_ids()[..2], &[1, 2]);
        assert_eq!(shortlist.vocab_to_shortlist(0), None);
        assert_eq!(shortlist.map_shortlist_to_vocab(9), None);
        let rows: Vec<u8> = (0..QWEN4_VOCAB_SIZE as u32)
            .flat_map(u32::to_le_bytes)
            .collect();
        let packed = shortlist.gather_bf16_rows(&rows, 2).unwrap();
        assert_eq!(packed.len(), shortlist.token_ids().len() * 4);
        for (index, &bytes) in packed.as_chunks::<4>().0.iter().enumerate() {
            let id = u32::from_le_bytes(bytes);
            assert_eq!(shortlist.map_shortlist_to_vocab(index as u32), Some(id));
            assert_eq!(shortlist.vocab_to_shortlist(id), Some(index as u32));
        }
        assert!(shortlist.gather_bf16_rows(&rows[1..], 2).is_err());
        assert!(shortlist.gather_bf16_rows(&[0; 2], 0).is_err());
        assert!(shortlist.gather_bf16_rows(&[], usize::MAX).is_err());
    }

    #[test]
    fn qwen4_shortlist_live_coverage_and_tokenizer_fallback() {
        let configured = std::env::var_os("BARE_QWEN4_REFERENCE_DIR");
        let root = configured
            .as_deref()
            .map(Path::new)
            .unwrap_or_else(|| Path::new("/home/decapostos/Qwen4-35B-A3B"));
        if configured.is_none() && !root.is_dir() {
            eprintln!("set BARE_QWEN4_REFERENCE_DIR to run the shortlist coverage test");
            return;
        }
        let shortlist = DraftShortlist::for_qwen4(root, DEFAULT_SHORTLIST_LEN).unwrap();
        let fallback =
            DraftShortlist::for_qwen4(root.join("tokenizer-compat"), DEFAULT_SHORTLIST_LEN)
                .unwrap();
        assert_eq!(shortlist, fallback);
        let maximum = DraftShortlist::for_qwen4(root, usize::MAX).unwrap();
        assert_eq!(
            maximum.token_ids().len(),
            QWEN4_BASE_VOCAB_SIZE + REQUIRED.len()
        );
        let ids = shortlist.token_ids();
        assert_eq!(ids.len(), DEFAULT_SHORTLIST_LEN);
        assert!(ids.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(REQUIRED
            .iter()
            .all(|&id| shortlist.vocab_to_shortlist(id).is_some()));
        assert!(
            (248077..QWEN4_VOCAB_SIZE as u32).all(|id| maximum.vocab_to_shortlist(id).is_none())
        );
        assert!(ids
            .iter()
            .all(|id| (*id as usize) < QWEN4_BASE_VOCAB_SIZE || REQUIRED.contains(id)));

        let tokenizer = Qwen4Tokenizer::from_dir(root).unwrap();
        let encoder = Qwen4ChatEncoder::new(&tokenizer);
        let messages: Vec<ChatValue> = serde_json::from_str(r#"[
          {"role":"developer","content":"Review the changes and record exactly one highlighted finding per failing check."},
          {"role":"user","content":"Explain ownership in a Rust iterator. Check the boundary cases and explain why the proof works.\nfn sorted<T: Ord>(items: &[T]) -> bool {\n    items.windows(2).all(|pair| pair[0] <= pair[1])\n}"},
          {"role":"assistant","reasoning_content":"Inspect the invariant and use a counterexample.","content":"The slice is borrowed. In Python the equivalent is:\nfrom collections.abc import Sequence\n\ndef sorted_pairwise(items: Sequence[int]) -> bool:\n    return all(a <= b for a, b in zip(items, items[1:]))\n"},
          {"role":"user","content":"Evaluate ∑_{k=1}^n k² = n(n+1)(2n+1)/6; verify for n=17. Consider √2, λ→0, aₙ≥0, and matrix [[1,2],[3,4]]. Parse JSON {\"status\":true,\"rows\":[null,42,3.25e-7],\"nested\":{\"id\":\"job-003\"}}."},
          {"role":"assistant","content":"I’ll check the arithmetic.", "tool_calls":[{"id":"a","type":"function","function":{"name":"calculate","arguments":{"expr":"17*18*35/6","format":"json"}}}]},
          {"role":"tool","tool_call_id":"a","content":"{\"result\":1785,\"elapsed_ms\":0.015,\"errors\":[]}"},
          {"role":"user","content":"Summarize the result and give a regression test for empty input. Include Unicode literals café, 日本語, مرحبا, and 🚀."}
        ]"#).unwrap();
        let tools: Vec<ChatValue> = serde_json::from_str(r#"[
          {"type":"function","function":{"name":"calculate","description":"Evaluate arithmetic","parameters":{"type":"object","properties":{"expr":{"type":"string"},"format":{"type":"string","enum":["json","text"]}},"required":["expr"]}}}
        ]"#).unwrap();
        let corpus = encoder
            .render_tokens(
                &messages,
                Some(&tools),
                ChatOptions {
                    add_generation_prompt: true,
                    ..ChatOptions::default()
                },
            )
            .unwrap();
        assert!(!corpus.is_empty());
        let covered = corpus
            .iter()
            .filter(|&&id| shortlist.vocab_to_shortlist(id).is_some())
            .count();
        println!(
            "64K draft shortlist coverage: {covered}/{} occurrences ({:.6}%)",
            corpus.len(),
            100.0 * covered as f64 / corpus.len() as f64
        );
    }

    fn synthetic_tekken_json(num_special: usize, vocab_size: usize) -> String {
        let inner = vocab_size - num_special;
        assert!(inner >= 256);
        let mut vocab = Vec::with_capacity(inner);
        for i in 0..256 {
            let b64 = BASE64_STANDARD.encode([i as u8]);
            vocab.push(format!(
                r#"{{"rank":{i},"token_bytes":"{b64}","token_str":null}}"#
            ));
        }
        for rank in 256..inner {
            let extra = rank - 256;
            let bytes = [0xF1, (extra >> 8) as u8, extra as u8];
            let b64 = BASE64_STANDARD.encode(bytes);
            vocab.push(format!(
                r#"{{"rank":{rank},"token_bytes":"{b64}","token_str":null}}"#
            ));
        }
        let specials = [
            (0, "<unk>"),
            (1, "<s>"),
            (2, "</s>"),
            (9, "[TOOL_CALLS]"),
            (32, "[ARGS]"),
            (34, "[THINK]"),
            (35, "[/THINK]"),
        ]
        .into_iter()
        .filter(|(rank, _)| *rank < num_special)
        .map(|(rank, token)| {
            format!(r#"{{"rank":{rank},"token_str":"{token}","is_control":true}}"#)
        })
        .collect::<Vec<_>>()
        .join(",");
        format!(
            r#"{{
              "config": {{
                "pattern": {pattern},
                "num_vocab_tokens": {vocab_size},
                "default_num_special_tokens": {num_special},
                "version": "v15"
              }},
              "special_tokens": [{specials}],
              "vocab": [{vocab}]
            }}"#,
            pattern = serde_json::to_string(crate::tekken::TEKKEN_V15_PATTERN).unwrap(),
            vocab = vocab.join(","),
        )
    }

    fn write_tekken_dir(tag: &str, json: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "bare-nemochonk-shortlist-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tekken.json"), json).unwrap();
        dir
    }

    #[test]
    fn nemochonk_shortlist_keeps_protocol_bytes_and_rank_prefix() {
        use crate::model_engine::ModelKind;
        use crate::tekken::TekkenTokenizer;

        let json = synthetic_tekken_json(36, 512);
        let dir = write_tekken_dir("tiny", &json);
        let tok = TekkenTokenizer::from_dir(&dir).unwrap();
        assert_eq!(tok.vocab_size(), 512);
        let shortlist = DraftShortlist::for_model_dir(&dir, ModelKind::NemoChonk, 400).unwrap();
        let ids = shortlist.token_ids();
        assert!(ids.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(ids.iter().all(|&id| (id as usize) < tok.vocab_size()));
        for piece in ["</s>", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"] {
            let id = tok.encode_special(piece).unwrap();
            assert!(
                shortlist.vocab_to_shortlist(id).is_some(),
                "missing protocol token {piece}"
            );
        }
        for byte in 0..=255u8 {
            let id = tok.num_special_tokens() + u32::from(byte);
            assert!(
                shortlist.vocab_to_shortlist(id).is_some(),
                "missing byte token {byte}"
            );
        }
        assert_eq!(ids, (0..400).collect::<Vec<_>>());
        let full = DraftShortlist::for_nemochonk(&dir, 512).unwrap();
        assert_eq!(full.token_ids(), (0..512).collect::<Vec<_>>());
        assert!(DraftShortlist::for_nemochonk(&dir, 16)
            .unwrap_err()
            .contains("at least"));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
