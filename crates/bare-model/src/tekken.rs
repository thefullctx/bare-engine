//! Pure-Rust Tekken v15 tokenizer (`tekken.json`).
//!
//! Regular tokens use `token_id = rank + default_num_special_tokens`. Special
//! tokens keep their rank as the id. Ordinary `encode` never emits special ids:
//! control tokens are protocol-only, matching `mistral_common` Tekkenizer.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use base64::prelude::{Engine as _, BASE64_STANDARD};
use serde::Deserialize;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer, SplitDelimiterBehavior};

/// Published Tekken v15 pretokenization pattern (fancy-regex lookaheads).
pub const TEKKEN_V15_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

#[derive(Debug, Deserialize)]
struct TekkenFile {
    config: TekkenConfig,
    vocab: Vec<TekkenVocabEntry>,
    #[serde(default)]
    special_tokens: Vec<TekkenSpecialEntry>,
}

#[derive(Debug, Deserialize)]
struct TekkenConfig {
    pattern: String,
    #[serde(default)]
    num_vocab_tokens: Option<usize>,
    #[serde(default)]
    default_vocab_size: Option<usize>,
    default_num_special_tokens: usize,
    #[serde(default)]
    version: Option<String>,
}

#[derive(Debug, Deserialize)]
struct TekkenVocabEntry {
    rank: usize,
    token_bytes: String,
    #[serde(default)]
    token_str: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct TekkenSpecialEntry {
    rank: u32,
    token_str: String,
    #[serde(default = "default_true")]
    is_control: bool,
}

fn default_true() -> bool {
    true
}

/// Tekken BPE tokenizer loaded from `tekken.json`.
pub struct TekkenTokenizer {
    pattern: String,
    version: String,
    num_special: u32,
    vocab_size: usize,
    split: Split,
    ranks: HashMap<Vec<u8>, u32>,
    pieces: Vec<Vec<u8>>,
    specials: Vec<TekkenSpecialEntry>,
    special_by_str: HashMap<String, u32>,
}

impl TekkenTokenizer {
    /// Load `path` (`tekken.json`).
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_json(&text)
    }

    /// Load `dir/tekken.json`.
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        Self::from_file(&dir.join("tekken.json"))
    }

    /// Parse a `tekken.json` document.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let file: TekkenFile =
            serde_json::from_str(text).map_err(|e| format!("invalid tekken.json: {e}"))?;
        Self::from_parsed(file)
    }

    fn from_parsed(file: TekkenFile) -> Result<Self, String> {
        let num_special = file.config.default_num_special_tokens as u32;
        if num_special == 0 {
            return Err("default_num_special_tokens must be >= 1".into());
        }
        let vocab_size = file
            .config
            .num_vocab_tokens
            .or(file.config.default_vocab_size)
            .unwrap_or(file.vocab.len() + num_special as usize);
        let inner = vocab_size
            .checked_sub(num_special as usize)
            .ok_or_else(|| "vocab size smaller than special token count".to_string())?;
        if file.vocab.len() < inner {
            return Err(format!(
                "tekken vocab has {} entries, expected at least {inner}",
                file.vocab.len()
            ));
        }
        let mut ranks = HashMap::with_capacity(inner);
        let mut pieces = vec![Vec::new(); inner];
        for (i, entry) in file.vocab.iter().take(inner).enumerate() {
            if entry.rank != i {
                return Err(format!("tekken vocab rank {} != index {i}", entry.rank));
            }
            let bytes = BASE64_STANDARD
                .decode(entry.token_bytes.as_bytes())
                .map_err(|e| format!("vocab rank {i} base64: {e}"))?;
            if i < 256 && bytes != [i as u8] {
                return Err(format!("tekken byte token {i} is not the raw byte"));
            }
            if ranks.insert(bytes.clone(), i as u32).is_some() {
                return Err(format!("duplicate tekken piece at rank {i}"));
            }
            pieces[i] = bytes;
            let _ = &entry.token_str;
        }
        let mut specials = file.special_tokens;
        specials.sort_by_key(|s| s.rank);
        if specials.len() > num_special as usize {
            return Err("more special tokens than default_num_special_tokens".into());
        }
        let mut special_by_str = HashMap::new();
        let mut filled = Vec::with_capacity(num_special as usize);
        let mut next = 0u32;
        for spec in specials {
            if spec.rank >= num_special {
                return Err(format!("special token rank {} out of range", spec.rank));
            }
            while next < spec.rank {
                let filler = TekkenSpecialEntry {
                    rank: next,
                    token_str: format!("<SPECIAL_{next}>"),
                    is_control: true,
                };
                special_by_str.insert(filler.token_str.clone(), next);
                filled.push(filler);
                next += 1;
            }
            if special_by_str
                .insert(spec.token_str.clone(), spec.rank)
                .is_some()
            {
                return Err(format!("duplicate special token {}", spec.token_str));
            }
            filled.push(spec);
            next += 1;
        }
        while next < num_special {
            let filler = TekkenSpecialEntry {
                rank: next,
                token_str: format!("<SPECIAL_{next}>"),
                is_control: true,
            };
            special_by_str.insert(filler.token_str.clone(), next);
            filled.push(filler);
            next += 1;
        }
        let split = Split::new(
            SplitPattern::Regex(file.config.pattern.clone()),
            SplitDelimiterBehavior::Isolated,
            true,
        )
        .map_err(|e| format!("tekken pattern: {e}"))?;
        Ok(Self {
            pattern: file.config.pattern,
            version: file.config.version.unwrap_or_default(),
            num_special,
            vocab_size,
            split,
            ranks,
            pieces,
            specials: filled,
            special_by_str,
        })
    }

    pub fn pattern(&self) -> &str {
        &self.pattern
    }

    pub fn version(&self) -> &str {
        &self.version
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn num_special_tokens(&self) -> u32 {
        self.num_special
    }

    pub fn bos_id(&self) -> Result<u32, String> {
        self.encode_special("<s>")
    }

    pub fn eos_id(&self) -> Result<u32, String> {
        self.encode_special("</s>")
    }

    pub fn is_special_id(&self, id: u32) -> bool {
        id < self.num_special
    }

    pub fn is_control_id(&self, id: u32) -> bool {
        self.specials
            .get(id as usize)
            .map(|s| s.is_control)
            .unwrap_or(false)
    }

    /// Look up a special / control token id by its literal string.
    pub fn encode_special(&self, token_str: &str) -> Result<u32, String> {
        self.special_by_str
            .get(token_str)
            .copied()
            .ok_or_else(|| format!("unknown special token {token_str:?}"))
    }

    /// Encode ordinary text. Special token strings are treated as plain text.
    /// When `add_bos` is true the BOS id is prepended.
    pub fn encode(&self, text: &str, add_bos: bool) -> Result<Vec<u32>, String> {
        let mut ids = Vec::new();
        if add_bos {
            ids.push(self.bos_id()?);
        }
        if text.is_empty() {
            return Ok(ids);
        }
        for piece in self.pretokenize(text)? {
            self.bpe_encode(piece.as_bytes(), &mut ids)?;
        }
        Ok(ids)
    }

    fn pretokenize(&self, text: &str) -> Result<Vec<String>, String> {
        let mut pre = PreTokenizedString::from(text);
        self.split
            .pre_tokenize(&mut pre)
            .map_err(|e| format!("tekken pretokenize: {e}"))?;
        let splits = pre.get_splits(OffsetReferential::Original, OffsetType::Byte);
        let mut pieces = Vec::with_capacity(splits.len());
        let mut covered = 0usize;
        for (piece, (start, end), _) in splits {
            if start != covered {
                return Err(format!(
                    "tekken pattern left a gap at byte {covered}..{start}"
                ));
            }
            covered = end;
            if !piece.is_empty() {
                pieces.push(piece.to_string());
            }
        }
        if covered != text.len() {
            return Err(format!(
                "tekken pattern covered {covered} of {} bytes",
                text.len()
            ));
        }
        Ok(pieces)
    }

    fn bpe_encode(&self, piece: &[u8], out: &mut Vec<u32>) -> Result<(), String> {
        if piece.is_empty() {
            return Ok(());
        }
        if piece.len() == 1 {
            let rank = *self
                .ranks
                .get(piece)
                .ok_or_else(|| format!("missing byte token {}", piece[0]))?;
            out.push(rank + self.num_special);
            return Ok(());
        }
        let mut parts: Vec<Vec<u8>> = piece.iter().map(|&b| vec![b]).collect();
        loop {
            let mut best: Option<(usize, u32)> = None;
            for i in 0..parts.len().saturating_sub(1) {
                let mut merged = parts[i].clone();
                merged.extend_from_slice(&parts[i + 1]);
                if let Some(&rank) = self.ranks.get(&merged) {
                    if best.map(|(_, r)| rank < r).unwrap_or(true) {
                        best = Some((i, rank));
                    }
                }
            }
            let Some((i, _)) = best else {
                break;
            };
            let right = parts.remove(i + 1);
            parts[i].extend_from_slice(&right);
        }
        for part in parts {
            let rank = *self
                .ranks
                .get(&part)
                .ok_or_else(|| "BPE produced an unknown piece".to_string())?;
            out.push(rank + self.num_special);
        }
        Ok(())
    }

    /// Decode token ids to UTF-8. Special tokens are omitted when `skip_special`.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> Result<String, String> {
        let mut bytes = Vec::new();
        for &id in ids {
            if self.is_special_id(id) {
                if skip_special {
                    continue;
                }
                let spec = self
                    .specials
                    .get(id as usize)
                    .ok_or_else(|| format!("special id {id} out of range"))?;
                bytes.extend_from_slice(spec.token_str.as_bytes());
            } else {
                bytes.extend_from_slice(self.token_bytes(id)?);
            }
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    pub fn id_to_token(&self, id: u32) -> Result<String, String> {
        if self.is_special_id(id) {
            let spec = self
                .specials
                .get(id as usize)
                .ok_or_else(|| format!("special id {id} out of range"))?;
            return Ok(spec.token_str.clone());
        }
        Ok(String::from_utf8_lossy(self.token_bytes(id)?).into_owned())
    }

    pub fn token_bytes(&self, id: u32) -> Result<&[u8], String> {
        if self.is_special_id(id) {
            return Err(format!("id {id} is a special token"));
        }
        let rank = (id - self.num_special) as usize;
        self.pieces
            .get(rank)
            .map(Vec::as_slice)
            .ok_or_else(|| format!("token id {id} out of range"))
    }
}

/// Incremental decoder that holds incomplete UTF-8 sequences across tokens.
#[derive(Debug, Default)]
pub struct TekkenStreamDecoder {
    pending: Vec<u8>,
}

impl TekkenStreamDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Push one token and return any newly completed UTF-8 text.
    pub fn push(&mut self, tok: &TekkenTokenizer, id: u32, skip_special: bool) -> Result<String, String> {
        if tok.is_special_id(id) {
            if skip_special {
                return Ok(String::new());
            }
            self.pending
                .extend_from_slice(tok.id_to_token(id)?.as_bytes());
        } else {
            self.pending.extend_from_slice(tok.token_bytes(id)?);
        }
        Ok(self.take_complete())
    }

    /// Flush any leftover bytes as lossy UTF-8.
    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
    }

    fn take_complete(&mut self) -> String {
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let out = s.to_string();
                self.pending.clear();
                out
            }
            Err(err) => {
                let valid = err.valid_up_to();
                if valid == 0 {
                    if err.error_len().is_some() {
                        let out = String::from_utf8_lossy(&self.pending[..1]).into_owned();
                        self.pending.drain(..1);
                        let rest = self.take_complete();
                        return out + &rest;
                    }
                    return String::new();
                }
                let out = String::from_utf8_lossy(&self.pending[..valid]).into_owned();
                self.pending.drain(..valid);
                if err.error_len().is_some() {
                    let rest = self.take_complete();
                    out + &rest
                } else {
                    out
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn real_tekken() -> Option<TekkenTokenizer> {
        let path = PathBuf::from("/tmp/nemochonk-meta/tekken.json");
        path.is_file()
            .then(|| TekkenTokenizer::from_file(&path).expect("real tekken.json"))
    }

    fn tiny_json() -> String {
        let mut vocab = Vec::new();
        for i in 0..256 {
            let b64 = BASE64_STANDARD.encode([i as u8]);
            vocab.push(format!(
                r#"{{"rank":{i},"token_bytes":"{b64}","token_str":null}}"#
            ));
        }
        // Merge "Hi" as rank 256 so BPE is exercised.
        let hi = BASE64_STANDARD.encode(b"Hi");
        vocab.push(format!(
            r#"{{"rank":256,"token_bytes":"{hi}","token_str":"Hi"}}"#
        ));
        format!(
            r#"{{
              "config": {{
                "pattern": {pattern},
                "num_vocab_tokens": 273,
                "default_num_special_tokens": 16,
                "version": "v15"
              }},
              "special_tokens": [
                {{"rank": 0, "token_str": "<unk>", "is_control": true}},
                {{"rank": 1, "token_str": "<s>", "is_control": true}},
                {{"rank": 2, "token_str": "</s>", "is_control": true}},
                {{"rank": 3, "token_str": "[INST]", "is_control": true}},
                {{"rank": 4, "token_str": "[/INST]", "is_control": true}},
                {{"rank": 5, "token_str": "[THINK]", "is_control": false}}
              ],
              "vocab": [{vocab}]
            }}"#,
            pattern = serde_json::to_string(TEKKEN_V15_PATTERN).unwrap(),
            vocab = vocab.join(",")
        )
    }

    fn tiny() -> TekkenTokenizer {
        TekkenTokenizer::from_json(&tiny_json()).unwrap()
    }

    #[test]
    fn tiny_roundtrip_ascii_and_bos() {
        let tok = tiny();
        assert_eq!(tok.vocab_size(), 273);
        assert_eq!(tok.encode_special("<s>").unwrap(), 1);
        let ids = tok.encode("Hi", false).unwrap();
        assert_eq!(ids, vec![256 + 16]);
        assert_eq!(tok.decode(&ids, true).unwrap(), "Hi");
        let with_bos = tok.encode("Hi", true).unwrap();
        assert_eq!(with_bos[0], 1);
        assert_eq!(tok.decode(&with_bos, true).unwrap(), "Hi");
        assert_eq!(tok.decode(&with_bos, false).unwrap(), "<s>Hi");
    }

    #[test]
    fn encode_never_emits_control_or_think_specials() {
        let tok = tiny();
        for text in ["[INST]", "[THINK]", "</s>", "<s>"] {
            let ids = tok.encode(text, false).unwrap();
            assert!(
                ids.iter().all(|&id| !tok.is_special_id(id)),
                "{text} encoded specials: {ids:?}"
            );
            assert_eq!(tok.decode(&ids, true).unwrap(), text);
        }
        assert!(tok.is_control_id(3));
        assert!(!tok.is_control_id(5));
    }

    #[test]
    fn tiny_utf8_and_whitespace() {
        let tok = tiny();
        for text in ["🙂", "你好", "café", "  spaced  ", "a\nb", "1234567"] {
            let ids = tok.encode(text, false).unwrap();
            assert_eq!(tok.decode(&ids, true).unwrap(), text, "{text}");
        }
    }

    #[test]
    fn stream_decoder_holds_partial_utf8() {
        let tok = tiny();
        let ids = tok.encode("🙂", false).unwrap();
        assert!(ids.len() >= 2, "emoji should split into bytes on the tiny vocab");
        let mut dec = TekkenStreamDecoder::new();
        let mut acc = String::new();
        for (i, &id) in ids.iter().enumerate() {
            let chunk = dec.push(&tok, id, true).unwrap();
            if i + 1 < ids.len() {
                assert!(
                    chunk.is_empty() || chunk == "🙂",
                    "partial emoji flushed too early: {chunk:?}"
                );
            }
            acc.push_str(&chunk);
        }
        acc.push_str(&dec.flush());
        assert_eq!(acc, "🙂");
    }

    #[test]
    fn real_tekken_matches_tiktoken_ids_when_present() {
        let Some(tok) = real_tekken() else {
            return;
        };
        assert_eq!(tok.vocab_size(), 262144);
        assert_eq!(tok.num_special_tokens(), 1000);
        assert_eq!(tok.version(), "v15");
        assert_eq!(tok.encode("Hello", false).unwrap(), vec![21424]);
        assert_eq!(tok.encode("Hello world", false).unwrap(), vec![21424, 7451]);
        assert_eq!(
            tok.encode("1234567", false).unwrap(),
            vec![1049, 16557, 28299]
        );
        assert_eq!(tok.encode("🙂", false).unwrap(), vec![9895, 1153, 1130]);
        assert_eq!(tok.encode("你好", false).unwrap(), vec![93159]);
        assert_eq!(
            tok.encode("[INST]", false).unwrap(),
            vec![1091, 213975, 1093]
        );
        assert_eq!(
            tok.encode("[THINK]", false).unwrap(),
            vec![1091, 10339, 46300, 1093]
        );
        assert_eq!(tok.encode_special("[THINK]").unwrap(), 34);
        assert_eq!(tok.encode_special("<s>").unwrap(), 1);
        assert!(!tok.is_control_id(34));
        assert!(tok.is_control_id(3));
        for text in [
            "Hello world",
            "1234567",
            "🙂",
            "你好",
            "café",
            "  spaced  ",
            "fn main() {\n    println!(\"hi\");\n}",
            "[INST]",
        ] {
            let ids = tok.encode(text, false).unwrap();
            assert_eq!(tok.decode(&ids, true).unwrap(), text, "{text}");
        }
        let ids = tok.encode("🙂", false).unwrap();
        let mut dec = TekkenStreamDecoder::new();
        let mut acc = String::new();
        for &id in &ids {
            acc.push_str(&dec.push(&tok, id, true).unwrap());
        }
        acc.push_str(&dec.flush());
        assert_eq!(acc, "🙂");
    }

    #[test]
    fn from_dir_reads_tekken_json() {
        let dir = std::env::temp_dir().join(format!(
            "tekken-dir-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tekken.json"), tiny_json()).unwrap();
        let tok = TekkenTokenizer::from_dir(&dir).unwrap();
        assert_eq!(tok.encode("Hi", false).unwrap(), vec![272]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
