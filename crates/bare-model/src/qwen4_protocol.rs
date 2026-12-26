//! Qwen4's segment-based chat encoding and assistant response protocol.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::LazyLock;

use serde::de::{MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Number, Value};
use tokenizers::utils::SysRegex;
use tokenizers::{AddedToken, Tokenizer};

const BASE_VOCAB_SIZE: u32 = 248044;
const VOCAB_SIZE: u32 = 248320;
pub const BOS_TOKEN_ID: u32 = 248044;
pub const EOS_TOKEN_IDS: [u32; 2] = [248046, 248044];
pub const THINK_OPEN_ID: u32 = 248068;
pub const THINK_CLOSE_ID: u32 = 248069;
pub const TOOL_OPEN_ID: u32 = 248058;
pub const TOOL_CLOSE_ID: u32 = 248059;

const IM_END: &str = "<|im_end|>";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";

pub struct Qwen4Tokenizer {
    literal: Tokenizer,
    controls: HashMap<String, u32>,
}

/// Published Qwen4 tokenizers contain base64 byte pieces in merge-rank order.
/// Build the ByteLevel BPE in memory without running checkpoint Python code.
fn native_tokenizer(dir: &Path) -> Result<Tokenizer, String> {
    use tokenizers::models::bpe::{Vocab, BPE};
    use tokenizers::pre_tokenizers::{
        byte_level::ByteLevel,
        sequence::Sequence,
        split::{Split, SplitPattern},
    };
    use tokenizers::SplitDelimiterBehavior;

    let path = dir.join("tokenizer_config.json");
    let config: Value = serde_json::from_slice(
        &std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?,
    )
    .map_err(|e| format!("{}: {e}", path.display()))?;
    let regex = config["pretokenize_regex"]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or("missing or empty Qwen4 pretokenize_regex")?;
    let split = Split::new(
        SplitPattern::Regex(regex.to_owned()),
        SplitDelimiterBehavior::Isolated,
        false,
    )
    .map_err(|e| e.to_string())?;
    let mut alphabet = ['\0'; 256];
    for (&ch, &byte) in crate::tokenizer::byte_level_alphabet() {
        alphabet[byte as usize] = ch;
    }
    let pieces = crate::qwen4_shortlist::tiktoken_pieces(dir)?;
    let mut vocab = Vocab::default();
    let mut merges = Vec::with_capacity(pieces.len());
    for (rank, bytes) in pieces.iter().enumerate() {
        let piece: String = bytes.iter().map(|&b| alphabet[b as usize]).collect();
        // All pairs producing this piece have its rank. Whole pre-token matches
        // also work for vocabulary entries with no binary decomposition.
        for (i, _) in piece.char_indices().skip(1) {
            let (left, right) = piece.split_at(i);
            if vocab.contains_key(left) && vocab.contains_key(right) {
                merges.push((left.to_owned(), right.to_owned()));
            }
        }
        if vocab.insert(piece, rank as u32).is_some() {
            return Err(format!("duplicate tiktoken piece at rank {rank}"));
        }
    }
    if alphabet
        .iter()
        .any(|ch| !vocab.contains_key(&ch.to_string()))
    {
        return Err("Qwen4 vocabulary is missing a byte token".into());
    }
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .ignore_merges(true)
        .build()
        .map_err(|e| e.to_string())?;
    let mut tokenizer = Tokenizer::new(bpe);
    let byte_level = ByteLevel::new(false, false, false);
    tokenizer.with_pre_tokenizer(Some(Sequence::new(vec![split.into(), byte_level.into()])));
    tokenizer.with_decoder(Some(byte_level));
    let special: Vec<_> = (BASE_VOCAB_SIZE..VOCAB_SIZE)
        .map(|id| {
            let name = config["added_tokens_decoder"][id.to_string()]["content"]
                .as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| format!("<|reserved_token_{id}|>"));
            AddedToken::from(name, true)
        })
        .collect();
    tokenizer.add_special_tokens(&special);
    // The tokenizer skips duplicates and reuses IDs for ordinary BPE pieces.
    // Check the declared positions before reading back the assigned IDs.
    for (id, token) in (BASE_VOCAB_SIZE..VOCAB_SIZE).zip(&special) {
        if tokenizer.token_to_id(&token.content) != Some(id) {
            return Err(format!("expected control {:?} at ID {id}", token.content));
        }
    }
    Ok(tokenizer)
}

impl Qwen4Tokenizer {
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref();
        let compat = dir.join("tokenizer-compat/tokenizer.json");
        let path = if compat.is_file() {
            compat
        } else {
            dir.join("tokenizer.json")
        };
        let mut literal = if !path.is_file() && dir.join("tiktoken.model").is_file() {
            native_tokenizer(dir).map_err(|error| format!("{}: {error}", dir.display()))?
        } else {
            Tokenizer::from_file(&path).map_err(|error| format!("{}: {error}", path.display()))?
        };
        let added = literal.get_added_tokens_decoder();
        let mut controls = HashMap::new();
        let mut special = Vec::new();
        for id in BASE_VOCAB_SIZE..VOCAB_SIZE {
            let text = added.get(&id).map_or_else(
                || format!("<|reserved_token_{id}|>"),
                |token| token.content.clone(),
            );
            controls.insert(text.clone(), id);
            special.push(AddedToken::from(text, true));
        }
        for (text, id) in [
            ("<|endoftext|>", BOS_TOKEN_ID),
            ("<|im_start|>", 248045),
            (IM_END, EOS_TOKEN_IDS[0]),
            (TOOL_OPEN, TOOL_OPEN_ID),
            (TOOL_CLOSE, TOOL_CLOSE_ID),
            (THINK_OPEN, THINK_OPEN_ID),
            (THINK_CLOSE, THINK_CLOSE_ID),
        ] {
            if controls.get(text) != Some(&id) {
                return Err(format!(
                    "{}: expected control {text} at ID {id}",
                    path.display()
                ));
            }
        }
        // FIM markers are ordinary AddedTokens in the compatibility file. Qwen4 treats
        // them as controls alongside the named and reserved special tokens.
        special.extend(
            added
                .iter()
                .filter(|(id, _)| **id < BASE_VOCAB_SIZE || **id >= VOCAB_SIZE)
                .map(|(_, token)| AddedToken::from(token.content.clone(), true)),
        );
        literal.add_special_tokens(&special);
        for (text, id) in &controls {
            if literal.token_to_id(text) != Some(*id) {
                return Err(format!(
                    "{}: unexpected vocabulary ID for {text}",
                    path.display()
                ));
            }
        }
        // The tokenizers flag sends special-token spellings through ordinary BPE.
        literal.set_encode_special_tokens(true);
        literal.with_padding(None);
        literal
            .with_truncation(None)
            .map_err(|error| error.to_string())?;
        Ok(Self { literal, controls })
    }

    pub fn tokenize_segment(&self, text: &str, allow_special: bool) -> Result<Vec<u32>, String> {
        let mut ids = Vec::new();
        let mut start = 0;
        if allow_special {
            for (offset, _) in text.match_indices('<') {
                let suffix = &text[offset + 1..];
                let Some(end) = suffix.find(['<', '>']) else {
                    break;
                };
                let candidate = &text[offset..offset + end + 2];
                if let Some(&id) = self.controls.get(candidate) {
                    self.encode_literal(&text[start..offset], &mut ids)?;
                    ids.push(id);
                    start = offset + candidate.len();
                }
            }
        }
        self.encode_literal(&text[start..], &mut ids)?;
        Ok(ids)
    }

    fn encode_literal(&self, text: &str, ids: &mut Vec<u32>) -> Result<(), String> {
        if !text.is_empty() {
            let encoding = self
                .literal
                .encode(text, false)
                .map_err(|error| error.to_string())?;
            let ordinary = encoding.get_ids();
            if ordinary.iter().any(|&id| id >= BASE_VOCAB_SIZE) {
                return Err("literal encoding returned a control token".into());
            }
            ids.extend_from_slice(ordinary);
        }
        Ok(())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, String> {
        if let Some(id) = ids.iter().find(|&&id| id >= VOCAB_SIZE) {
            return Err(format!("invalid Qwen4 token ID {id}"));
        }
        self.literal
            .decode(ids, false)
            .map_err(|error| error.to_string())
    }
}

/// Deserialize this directly from the request JSON to retain wire order. The
/// reference encoder prints function schemas and nested argument objects in that
/// order, which affects BPE token IDs.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum ChatValue {
    Null,
    Bool(bool),
    Number(Number),
    String(String),
    Array(Vec<Self>),
    #[serde(deserialize_with = "ordered_members")]
    Object(Vec<(String, Self)>),
}

fn ordered_members<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<(String, ChatValue)>, D::Error> {
    struct Members;
    impl<'de> Visitor<'de> for Members {
        type Value = Vec<(String, ChatValue)>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a JSON object")
        }

        fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
            let mut entries: Self::Value = Vec::new();
            while let Some((key, value)) = map.next_entry()? {
                if let Some((_, old)) = entries.iter_mut().find(|(name, _)| *name == key) {
                    *old = value;
                } else {
                    entries.push((key, value));
                }
            }
            Ok(entries)
        }
    }
    d.deserialize_map(Members)
}

impl ChatValue {
    fn get(&self, key: &str) -> Option<&Self> {
        let Self::Object(fields) = self else {
            return None;
        };
        fields
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value)
    }

    fn str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    fn list(&self) -> Option<&[Self]> {
        match self {
            Self::Array(values) => Some(values),
            _ => None,
        }
    }

    fn is_falsy(&self) -> bool {
        match self {
            Self::Null | Self::Bool(false) => true,
            Self::Bool(true) => false,
            Self::Number(value) => value.as_f64() == Some(0.0),
            Self::String(text) => text.is_empty(),
            Self::Array(items) => items.is_empty(),
            Self::Object(fields) => fields.is_empty(),
        }
    }

    fn role(&self) -> &str {
        self.get("role").and_then(Self::str).unwrap_or_default()
    }

    fn text(&self) -> String {
        self.str().map_or_else(|| self.json(), str::to_owned)
    }

    fn id(&self) -> Option<String> {
        match self {
            Self::Null => None,
            Self::Bool(true) => Some("True".into()),
            Self::Bool(false) => Some("False".into()),
            _ => Some(self.text()),
        }
    }

    fn json(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    fn write_json(&self, out: &mut String) {
        fn quote(text: &str, out: &mut String) {
            out.push_str(&serde_json::to_string(text).expect("serializing a string"));
        }
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(value) => out.push_str(if *value { "true" } else { "false" }),
            Self::Number(value) => {
                if value.is_f64() {
                    let value = value.as_f64().expect("floating point number");
                    let repr = if value.abs() >= 1e16 || (value != 0.0 && value.abs() < 1e-4) {
                        format!("{value:e}")
                    } else {
                        format!("{value:?}")
                    };
                    if let Some((mantissa, exponent)) = repr.split_once('e') {
                        let exponent: i32 = exponent.parse().expect("valid float exponent");
                        write!(out, "{mantissa}e{exponent:+03}").expect("writing into String");
                    } else {
                        out.push_str(&repr);
                    }
                } else {
                    write!(out, "{value}").expect("writing into String");
                }
            }
            Self::String(text) => quote(text, out),
            Self::Array(values) => {
                out.push('[');
                for (index, value) in values.iter().enumerate() {
                    if index != 0 {
                        out.push_str(", ");
                    }
                    value.write_json(out);
                }
                out.push(']');
            }
            Self::Object(fields) => {
                out.push('{');
                for (index, (key, value)) in fields.iter().enumerate() {
                    if index != 0 {
                        out.push_str(", ");
                    }
                    quote(key, out);
                    out.push_str(": ");
                    value.write_json(out);
                }
                out.push('}');
            }
        }
    }
}

pub const SUPPORTED_REASONING_EFFORTS: [&str; 4] = ["xhigh", "high", "low", "off"];

pub fn normalize_thinking_controls(
    enable_thinking: Option<bool>,
    effort: Option<&str>,
) -> Result<&str, String> {
    match (enable_thinking, effort) {
        (Some(false), None) => Ok("off"),
        (_, None) => Ok("high"),
        (_, Some(effort)) if !SUPPORTED_REASONING_EFFORTS.contains(&effort) => {
            Err(format!("unsupported reasoning_effort: {effort:?}"))
        }
        (Some(enabled), Some(effort)) if enabled == (effort == "off") => Err(format!(
            "conflicting thinking settings: enable_thinking={enabled} reasoning_effort={effort:?}"
        )),
        (_, Some(effort)) => Ok(effort),
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(default)]
pub struct ChatOptions<'a> {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<&'a str>,
    /// Both omitted and null preserve history.
    pub preserve_thinking: Option<bool>,
    /// Opt into the padded off-mode prefill. The shipped encoder uses a tight block.
    pub pad_disabled_thinking: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct EncodeSegment {
    pub text: String,
    pub allow_special: bool,
    pub trainable: bool,
    pub tag: &'static str,
}

fn segment(
    segs: &mut Vec<EncodeSegment>,
    text: impl Into<String>,
    special: bool,
    trainable: bool,
    tag: &'static str,
) {
    let text = text.into();
    if !text.is_empty() {
        segs.push(EncodeSegment {
            text,
            allow_special: special,
            trainable,
            tag,
        });
    }
}

fn control(segs: &mut Vec<EncodeSegment>, text: impl Into<String>, tag: &'static str) {
    segment(segs, text, true, false, tag);
}

fn data(
    segs: &mut Vec<EncodeSegment>,
    text: impl Into<String>,
    trainable: bool,
    tag: &'static str,
) {
    segment(segs, text, false, trainable, tag);
}

pub struct Qwen4ChatEncoder<'a> {
    tokenizer: &'a Qwen4Tokenizer,
}

impl<'a> Qwen4ChatEncoder<'a> {
    pub fn new(tokenizer: &'a Qwen4Tokenizer) -> Self {
        Self { tokenizer }
    }

    pub fn encode_segments(
        &self,
        messages: &[ChatValue],
        tools: Option<&[ChatValue]>,
        options: ChatOptions<'_>,
    ) -> Result<Vec<EncodeSegment>, String> {
        Ok(encode_chat(messages, tools.unwrap_or_default(), options)?.0)
    }

    pub fn render_tokens(
        &self,
        messages: &[ChatValue],
        tools: Option<&[ChatValue]>,
        options: ChatOptions<'_>,
    ) -> Result<Vec<u32>, String> {
        self.to_tokens(&self.encode_segments(messages, tools, options)?)
    }

    /// The rendered history, without generation prefill, and each completed
    /// normalized message's end offset. The first offset is the end of
    /// the synthetic instructions turn, so callers can also cache it on its own.
    pub fn render_history_tokens(
        &self,
        messages: &[ChatValue],
        tools: Option<&[ChatValue]>,
        mut options: ChatOptions<'_>,
    ) -> Result<(Vec<u32>, Vec<usize>), String> {
        options.add_generation_prompt = false;
        let (segments, boundaries) = encode_chat(messages, tools.unwrap_or_default(), options)?;
        let mut ids = Vec::new();
        let mut offsets = Vec::with_capacity(boundaries.len());
        let mut start = 0;
        for end in boundaries {
            self.extend_tokens(&segments[start..end], &mut ids)?;
            offsets.push(ids.len());
            start = end;
        }
        Ok((ids, offsets))
    }

    pub fn to_tokens(&self, segments: &[EncodeSegment]) -> Result<Vec<u32>, String> {
        let mut ids = Vec::new();
        self.extend_tokens(segments, &mut ids)?;
        Ok(ids)
    }

    fn extend_tokens(&self, segments: &[EncodeSegment], ids: &mut Vec<u32>) -> Result<(), String> {
        for segment in segments {
            ids.extend(
                self.tokenizer
                    .tokenize_segment(&segment.text, segment.allow_special)?,
            );
        }
        Ok(())
    }
}

fn python_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}

fn tool_function(call: &ChatValue) -> &ChatValue {
    match call.get("function") {
        Some(function @ ChatValue::Object(_)) => function,
        _ => call,
    }
}

impl ChatValue {
    fn set(&mut self, key: &str, value: Self) {
        if let Self::Object(fields) = self {
            if let Some((_, old)) = fields.iter_mut().find(|(name, _)| name == key) {
                *old = value;
            } else {
                fields.push((key.into(), value));
            }
        }
    }

    fn take(&mut self, key: &str) -> Option<Self> {
        let Self::Object(fields) = self else {
            return None;
        };
        let index = fields.iter().position(|(name, _)| name == key)?;
        Some(fields.remove(index).1)
    }
}

pub fn normalize_messages(
    messages: &[ChatValue],
    preserve_thinking: bool,
) -> Result<Vec<ChatValue>, String> {
    let last_user = if preserve_thinking {
        None
    } else {
        messages
            .iter()
            .rposition(|message| message.role() == "user")
    };
    let mut messages = messages.to_vec();
    for (index, message) in messages.iter_mut().enumerate() {
        match message.role() {
            "developer" => message.set("role", ChatValue::String("system".into())),
            "system" | "user" | "assistant" | "tool" => {}
            role => return Err(format!("unsupported message role: {role:?}")),
        }
        if message.get("reasoning_content").is_none() {
            if let Some(reasoning) = message.take("reasoning") {
                message.set("reasoning_content", reasoning);
            }
        }
        if last_user.is_some_and(|last| index < last) && message.role() == "assistant" {
            message.set("reasoning_content", ChatValue::Array(Vec::new()));
        }
    }
    reorder_tool_results(&mut messages);
    Ok(messages)
}

fn reorder_tool_results(messages: &mut [ChatValue]) {
    let mut calls = HashMap::new();
    for run in messages.chunk_by_mut(|left, right| left.role() == "tool" && right.role() == "tool")
    {
        match run[0].role() {
            "assistant" => {
                calls.clear();
                if let Some(tools) = run[0].get("tool_calls").and_then(ChatValue::list) {
                    for (index, call) in tools.iter().enumerate() {
                        if let Some(id) = call.get("id").and_then(ChatValue::id) {
                            calls.entry(id).or_insert_with(|| {
                                (index, tool_function(call).get("name").cloned())
                            });
                        }
                    }
                }
            }
            "tool" => {
                let resolve = |message: &ChatValue| {
                    let id = message
                        .get("tool_call_id")
                        .or_else(|| message.get("id"))?
                        .id()?;
                    calls.get(&id)
                };
                if run.iter().all(|message| resolve(message).is_some()) {
                    run.sort_by_cached_key(|message| resolve(message).map(|(index, _)| *index));
                    for message in run {
                        if let Some((_, Some(name))) = resolve(message) {
                            if !matches!(name, ChatValue::Null) {
                                message.set("tool", name.clone());
                                if message.get("name").is_some() {
                                    message.set("name", name.clone());
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

fn encode_chat(
    messages: &[ChatValue],
    tools: &[ChatValue],
    options: ChatOptions<'_>,
) -> Result<(Vec<EncodeSegment>, Vec<usize>), String> {
    let effort = normalize_thinking_controls(options.enable_thinking, options.reasoning_effort)?;
    let messages = normalize_messages(messages, options.preserve_thinking.unwrap_or(true))?;
    let mut segs = Vec::new();
    let mut boundaries = Vec::with_capacity(messages.len() + 1);
    control(&mut segs, "<|im_start|>system\n", "sys/role");
    data(
        &mut segs,
        format!("Reasoning effort is set to {effort}."),
        false,
        "sys/content",
    );
    if !tools.is_empty() {
        control(&mut segs, "\n\n", "sys/sep");
        render_tools(&mut segs, tools)?;
    }
    control(&mut segs, "<|im_end|>\n", "sys/role");
    boundaries.push(segs.len());

    for message in &messages {
        let role = message.role();
        let content = message.get("content").unwrap_or(&ChatValue::Null);
        match role {
            "assistant" => render_assistant(&mut segs, message, content)?,
            "system" | "user" | "tool" => {
                let (role_tag, content_tag, close) = match role {
                    "system" => ("sys/role", "sys/content", "<|im_end|>\n"),
                    "user" => ("user/role", "user/content", "<|im_end|>\n"),
                    _ => ("tool/role", "tool/content", "\n<|im_end|>\n"),
                };
                control(&mut segs, format!("<|im_start|>{role}\n"), role_tag);
                render_content(&mut segs, content, content_tag, false)?;
                control(&mut segs, close, role_tag);
            }
            _ => unreachable!("message roles were normalized"),
        }
        boundaries.push(segs.len());
    }
    if options.add_generation_prompt {
        control(&mut segs, "<|im_start|>assistant\n", "gen");
        control(&mut segs, THINK_OPEN, "gen");
        if effort == "off" {
            if options.pad_disabled_thinking {
                control(&mut segs, "\n\n", "gen");
            }
            control(&mut segs, THINK_CLOSE, "gen");
            if options.pad_disabled_thinking {
                control(&mut segs, "\n\n", "gen");
            }
        }
    }
    Ok((segs, boundaries))
}

fn render_content(
    segs: &mut Vec<EncodeSegment>,
    content: &ChatValue,
    tag: &'static str,
    trainable: bool,
) -> Result<(), String> {
    match content {
        ChatValue::Null => {}
        ChatValue::Array(parts) => {
            for part in parts {
                if let Some(text) = part.str() {
                    data(segs, text, trainable, tag);
                    continue;
                }
                let kind = part.get("type").and_then(ChatValue::str);
                let (media, media_type) = match kind {
                    Some("text") => {
                        let text = part
                            .get("text")
                            .filter(|value| !value.is_falsy())
                            .map_or(Some(""), ChatValue::str)
                            .ok_or("text content part must contain a string")?;
                        data(segs, text, trainable, tag);
                        continue;
                    }
                    Some("image" | "image_url") => {
                        ("<|vision_start|><|image_pad|><|vision_end|>", "image")
                    }
                    Some("video" | "video_url") => {
                        ("<|vision_start|><|video_pad|><|vision_end|>", "video")
                    }
                    Some("audio" | "audio_url") => {
                        ("<|audio_start|><|audio_pad|><|audio_end|>", "audio")
                    }
                    _ => return Err(format!("unsupported content part type: {kind:?}")),
                };
                let tag = match tag {
                    "sys/content" => [
                        "sys/content/image",
                        "sys/content/video",
                        "sys/content/audio",
                    ],
                    "user/content" => [
                        "user/content/image",
                        "user/content/video",
                        "user/content/audio",
                    ],
                    "asst/content" => [
                        "asst/content/image",
                        "asst/content/video",
                        "asst/content/audio",
                    ],
                    _ => [
                        "tool/content/image",
                        "tool/content/video",
                        "tool/content/audio",
                    ],
                };
                let index = match media_type {
                    "image" => 0,
                    "video" => 1,
                    _ => 2,
                };
                control(segs, media, tag[index]);
            }
        }
        other => data(segs, other.text(), trainable, tag),
    }
    Ok(())
}

fn reasoning_text(reasoning: Option<&ChatValue>) -> Result<String, String> {
    match reasoning {
        None | Some(ChatValue::Null) => Ok(String::new()),
        Some(ChatValue::Array(parts)) => {
            let mut text = String::new();
            for part in parts {
                match part {
                    ChatValue::String(part) => text.push_str(part),
                    ChatValue::Object(_)
                        if matches!(part.get("type"), None | Some(ChatValue::Null))
                            || part.get("type").and_then(ChatValue::str) == Some("text") =>
                    {
                        let part = part
                            .get("text")
                            .map_or(Some(""), ChatValue::str)
                            .ok_or("reasoning text part must contain a string")?;
                        text.push_str(part);
                    }
                    _ => text.push_str(&part.text()),
                }
            }
            Ok(text)
        }
        Some(reasoning) => Ok(reasoning.text()),
    }
}

fn render_assistant(
    segs: &mut Vec<EncodeSegment>,
    message: &ChatValue,
    content: &ChatValue,
) -> Result<(), String> {
    control(segs, "<|im_start|>assistant\n", "asst/role");
    let reasoning = reasoning_text(message.get("reasoning_content"))?;
    segment(segs, THINK_OPEN, true, true, "asst/think");
    data(
        segs,
        reasoning.trim_matches(python_space),
        true,
        "asst/think",
    );
    segment(segs, THINK_CLOSE, true, true, "asst/think");

    let start = segs.len();
    render_content(segs, content, "asst/content", true)?;
    let body = &mut segs[start..];
    for part in body.iter_mut() {
        if part.allow_special {
            break;
        }
        part.text = part.text.trim_start_matches(python_space).to_owned();
        if !part.text.is_empty() {
            break;
        }
    }
    for part in body.iter_mut().rev() {
        if part.allow_special {
            break;
        }
        part.text
            .truncate(part.text.trim_end_matches(python_space).len());
        if !part.text.is_empty() {
            break;
        }
    }

    if let Some(calls) = message.get("tool_calls").filter(|value| !value.is_falsy()) {
        let calls = calls
            .list()
            .ok_or("assistant tool_calls must be an array")?;
        for call in calls {
            render_tool_call(segs, call)?;
        }
    }
    segment(segs, IM_END, true, true, "asst/role");
    control(segs, "\n", "asst/role");
    Ok(())
}

fn render_tools(segs: &mut Vec<EncodeSegment>, tools: &[ChatValue]) -> Result<(), String> {
    control(
        segs,
        concat!(
            "# Tools\n\n",
            "You may call one or more functions to assist with the user query.\n\n",
            "You are provided with function signatures within <tools></tools> XML tags:\n",
            "<tools>\n"
        ),
        "tools/prose",
    );
    for tool in tools {
        if !matches!(tool, ChatValue::Object(_)) {
            return Err("unsupported tool spec".into());
        }
        let function = tool.get("function");
        let schema = match function {
            Some(_) if tool.get("type").and_then(ChatValue::str) == Some("function") => tool.json(),
            _ => format!(
                r#"{{"type": "function", "function": {}}}"#,
                function.unwrap_or(tool).json()
            ),
        };
        data(segs, schema, false, "tools/schema");
        control(segs, "\n", "tools/sep");
    }
    control(
        segs,
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
        "tools/prose2",
    );
    control(segs, "<tool_call>\n", "tools/ex");
    data(segs, "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n", false, "tools/ex");
    control(segs, TOOL_CLOSE, "tools/ex");
    Ok(())
}

fn render_tool_call(segs: &mut Vec<EncodeSegment>, call: &ChatValue) -> Result<(), String> {
    if !matches!(call, ChatValue::Object(_)) {
        return Err("tool call must be an object".into());
    }
    let function = tool_function(call);
    let name = function
        .get("name")
        .map_or(Some(""), ChatValue::str)
        .ok_or("tool name must be a string")?;
    let raw = function.get("arguments").unwrap_or(&ChatValue::Null);
    let arguments;
    let raw = match raw.str().map(|text| text.trim_matches(python_space)) {
        None => raw,
        Some("") => &ChatValue::Null,
        Some(text) => {
            arguments = serde_json::from_str(text)
                .map_err(|error| format!("tool arguments not valid JSON: {error}"))?;
            if matches!(arguments, ChatValue::Null) {
                return Err("unsupported tool arguments type".into());
            }
            &arguments
        }
    };
    let mut body = format!("<function={name}>\n");
    let mut append = |members: &[(String, ChatValue)]| {
        for (key, value) in members {
            writeln!(body, "<parameter={key}>\n{}\n</parameter>", value.text())
                .expect("writing into String");
        }
    };
    match raw {
        ChatValue::Null => {}
        ChatValue::Object(members) => append(members),
        ChatValue::Array(items) => {
            for item in items {
                let ChatValue::Object(members) = item else {
                    return Err("list argument element must be an object".into());
                };
                append(members);
            }
        }
        _ => return Err("unsupported tool arguments type".into()),
    }
    body.push_str("</function>\n");
    segment(segs, "<tool_call>\n", true, true, "tc/open");
    data(segs, body, true, "tc/body");
    segment(segs, TOOL_CLOSE, true, true, "tc/close");
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ParsedToolCall {
    pub name: String,
    pub arguments: Map<String, Value>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct AssistantResponse {
    pub reasoning_content: Option<String>,
    pub content: Option<String>,
    pub tool_calls: Vec<ParsedToolCall>,
}

static CALL_RE: LazyLock<SysRegex> = LazyLock::new(|| {
    SysRegex::new(r"(?s)<tool_call>\r?\n<function=.*?>\r?\n.*?</function>\r?\n</tool_call>")
        .expect("valid tool-call pattern")
});
static PARAMETER_RE: LazyLock<SysRegex> = LazyLock::new(|| {
    SysRegex::new(r"(?s)(?:^|\r?\n)<parameter=.*?>\r?\n.*?\r?\n</parameter>")
        .expect("valid parameter pattern")
});

fn strip_line_start(text: &str) -> Option<&str> {
    text.strip_prefix("\r\n")
        .or_else(|| text.strip_prefix('\n'))
}

fn strip_line_end(text: &str) -> Option<&str> {
    text.strip_suffix("\r\n")
        .or_else(|| text.strip_suffix('\n'))
}

fn split_header(text: &str) -> Option<(&str, &str)> {
    for (index, _) in text.match_indices('>') {
        if let Some(body) = strip_line_start(&text[index + 1..]) {
            return Some((&text[..index], body));
        }
    }
    None
}

fn tool_markup(call: &str) -> Option<(&str, &str)> {
    let body = strip_line_start(call.strip_prefix(TOOL_OPEN)?)?.strip_prefix("<function=")?;
    let body = strip_line_end(body.strip_suffix(TOOL_CLOSE)?)?.strip_suffix("</function>")?;
    split_header(body)
}

fn parameters(body: &str) -> impl Iterator<Item = (usize, usize, &str, &str)> {
    PARAMETER_RE.find_iter(body).filter_map(|(start, end)| {
        let parameter = &body[start..end];
        let parameter = strip_line_start(parameter)
            .unwrap_or(parameter)
            .strip_prefix("<parameter=")?;
        let (key, value) = split_header(parameter)?;
        let value = strip_line_end(value.strip_suffix("</parameter>")?)?;
        Some((start, end, key, value))
    })
}

fn id_after(ids: &[u32], start: usize, id: u32) -> Option<usize> {
    ids[start..]
        .iter()
        .position(|&value| value == id)
        .map(|offset| start + offset)
}

/// Parse original assistant body IDs, including any think prefill and excluding
/// the ChatML role header. Either generation-config EOS ID ends the body.
pub fn parse_assistant_response_ids(
    token_ids: &[u32],
    tokenizer: &Qwen4Tokenizer,
) -> Result<AssistantResponse, String> {
    let end = token_ids
        .iter()
        .position(|id| EOS_TOKEN_IDS.contains(id))
        .unwrap_or(token_ids.len());
    let ids = &token_ids[..end];
    let (reasoning_content, body_start) = if ids.first() == Some(&THINK_OPEN_ID) {
        let close = id_after(ids, 1, THINK_CLOSE_ID)
            .ok_or("incomplete assistant block: missing </think> control ID")?;
        (Some(tokenizer.decode(&ids[1..close])?), close + 1)
    } else {
        (None, 0)
    };
    let first = id_after(ids, body_start, TOOL_OPEN_ID).unwrap_or(ids.len());
    let prefix = tokenizer.decode(&ids[body_start..first])?;
    let mut response = AssistantResponse {
        reasoning_content,
        content: (!prefix.is_empty()).then_some(prefix),
        tool_calls: Vec::new(),
    };
    let mut position = first;
    while position < ids.len() {
        let close = id_after(ids, position + 1, TOOL_CLOSE_ID)
            .ok_or("incomplete assistant block: missing </tool_call> control ID")?;
        let xml = format!(
            "{TOOL_OPEN}{}{TOOL_CLOSE}",
            tokenizer.decode(&ids[position + 1..close])?
        );
        let (name, body) =
            tool_markup(&xml).ok_or("invalid tool-call function/parameter markup")?;
        let arguments = parameters(body)
            .map(|(_, _, key, raw)| (key.to_owned(), decode_value(raw, &Value::Null)))
            .collect();
        response.tool_calls.push(ParsedToolCall {
            name: name.into(),
            arguments,
        });
        position = id_after(ids, close + 1, TOOL_OPEN_ID).unwrap_or(ids.len());
    }
    Ok(response)
}

fn schema_type(schema: &Value) -> Option<String> {
    let schema = schema.as_object()?;
    if let Some(direct) = schema.get("type") {
        if let Some(kind) = direct.as_str() {
            return Some(kind.to_lowercase());
        }
        if let Some(kinds) = direct.as_array() {
            return Some(kinds.iter().find(|kind| *kind != "null").map_or_else(
                || "null".into(),
                |kind| {
                    kind.as_str()
                        .map_or_else(|| kind.to_string(), str::to_lowercase)
                },
            ));
        }
    }
    for union in ["anyOf", "oneOf"] {
        if let Some(choices) = schema.get(union).and_then(Value::as_array) {
            return choices
                .iter()
                .filter_map(schema_type)
                .find(|kind| kind != "null" && !kind.is_empty());
        }
    }
    if schema.contains_key("properties") {
        return Some("object".into());
    }
    if schema.contains_key("items") {
        return Some("array".into());
    }
    let options = schema.get("enum")?.as_array()?;
    let values = || options.iter().filter(|option| !option.is_null());
    let kind = if values().next().is_none() {
        "null"
    } else if values().all(Value::is_string) {
        "string"
    } else if values().all(Value::is_boolean) {
        "boolean"
    } else if values().all(|v| v.is_i64() || v.is_u64()) {
        "integer"
    } else if values().all(Value::is_number) {
        "number"
    } else {
        return None;
    };
    Some(kind.into())
}

fn decode_value(raw: &str, schema: &Value) -> Value {
    let kind = schema_type(schema);
    let literal = || Value::String(raw.into());
    if kind.as_deref() == Some("string") {
        return literal();
    }
    let Ok(value) = serde_json::from_str::<Value>(raw) else {
        return literal();
    };
    let valid = match kind.as_deref() {
        Some("integer") if value.is_f64() => {
            let number = value.as_f64().expect("floating point number");
            if number.fract() == 0.0 {
                if (0.0..18446744073709551616.0).contains(&number) {
                    return Value::from(number as u64);
                }
                if (-9223372036854775808.0..0.0).contains(&number) {
                    return Value::from(number as i64);
                }
            }
            false
        }
        Some("integer") => value.is_i64() || value.is_u64(),
        Some("number") => value.is_number(),
        Some("boolean") => value.is_boolean(),
        Some("object") => value.is_object(),
        Some("array") => value.is_array(),
        Some("null") => value.is_null(),
        _ => true,
    };
    if valid {
        value
    } else {
        literal()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Qwen4StreamEvent {
    Reasoning(String),
    Content(String),
    ToolCall {
        index: usize,
        id: String,
        name: String,
        arguments: String,
    },
}

/// Exact count of generated tokens that belong to the `<think>` block, from
/// token IDs. The count includes the `<think>` and `</think>` control tokens
/// the model generates, so `completion_tokens - reasoning_tokens` is the
/// answer (plus EOS). With `think_prefilled` the prompt already ends in
/// `<think>\n`, so generation starts inside the block; otherwise only a
/// leading generated `<think>` opens it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Qwen4ReasoningCounter {
    in_think: bool,
    seen: usize,
    count: usize,
}

impl Qwen4ReasoningCounter {
    pub fn new(think_prefilled: bool) -> Self {
        Self { in_think: think_prefilled, seen: 0, count: 0 }
    }

    /// Feeds one generated token; returns true when the count advanced.
    pub fn push(&mut self, id: u32) -> bool {
        let first = self.seen == 0;
        self.seen += 1;
        if !self.in_think {
            if first && id == THINK_OPEN_ID {
                self.in_think = true;
                self.count += 1;
                return true;
            }
            return false;
        }
        self.count += 1;
        if id == THINK_CLOSE_ID {
            self.in_think = false;
        }
        true
    }

    /// Feeds one token already classified as reasoning (structured sampling).
    pub fn push_reasoning(&mut self) {
        self.seen += 1;
        self.count += 1;
    }

    pub fn count(&self) -> usize {
        self.count
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StreamState {
    Start,
    Reasoning,
    Content,
    Tools,
    Finished,
}

/// Incremental decoded-text parser. Pass an ID prefix unique to this response.
/// The caller supplies EOS handling and must buffer incomplete UTF-8 tokens
/// before passing decoded deltas. Set in_think when the prompt prefills <think>.
pub struct Qwen4StreamParser<'a> {
    tools: &'a [Value],
    declared_only: bool,
    id_prefix: String,
    state: StreamState,
    buffer: String,
    next_index: usize,
}

fn partial_open_suffix(text: &str, tag: &str) -> usize {
    (1..tag.len())
        .rev()
        .find(|&len| text.ends_with(&tag[..len]))
        .unwrap_or(0)
}

impl<'a> Qwen4StreamParser<'a> {
    pub fn new(tools: &'a [Value], id_prefix: impl Into<String>, in_think: bool) -> Self {
        Self {
            tools,
            declared_only: false,
            id_prefix: id_prefix.into(),
            state: if in_think {
                StreamState::Reasoning
            } else {
                StreamState::Start
            },
            buffer: String::new(),
            next_index: 0,
        }
    }

    /// Qwen3.8 handles thinking at token boundaries. Parse only the answer,
    /// and never turn incomplete arguments or undeclared functions into calls.
    pub fn for_tool_content(tools: &'a [Value], id_prefix: impl Into<String>) -> Self {
        Self {
            state: StreamState::Content,
            declared_only: true,
            ..Self::new(tools, id_prefix, false)
        }
    }

    /// The text pushed last belongs to a call that is not complete yet.
    pub fn in_tool_call(&self) -> bool {
        self.state == StreamState::Tools
    }

    pub fn push(&mut self, text: &str) -> Vec<Qwen4StreamEvent> {
        let mut events = Vec::new();
        if self.state == StreamState::Finished {
            return events;
        }
        // Skip re-scanning incomplete calls until another close can have arrived.
        let search_start = if self.state == StreamState::Tools {
            self.buffer.len() - partial_open_suffix(&self.buffer, TOOL_CLOSE)
        } else {
            0
        };
        self.buffer.push_str(text);
        if self.state == StreamState::Start {
            if self.buffer.starts_with(THINK_OPEN) {
                self.buffer.drain(..THINK_OPEN.len());
                self.state = StreamState::Reasoning;
            } else if THINK_OPEN.starts_with(&self.buffer) {
                return events;
            } else {
                self.state = StreamState::Content;
            }
        }
        if self.state == StreamState::Reasoning {
            if let Some(end) = self.buffer.find(THINK_CLOSE) {
                self.emit_prefix(end, Qwen4StreamEvent::Reasoning, &mut events);
                self.buffer.drain(..THINK_CLOSE.len());
                self.state = StreamState::Content;
            } else {
                let end = self.buffer.len() - partial_open_suffix(&self.buffer, THINK_CLOSE);
                self.emit_prefix(end, Qwen4StreamEvent::Reasoning, &mut events);
                return events;
            }
        }
        if self.state == StreamState::Content {
            if let Some(end) = self.buffer.find(TOOL_OPEN) {
                self.emit_prefix(end, Qwen4StreamEvent::Content, &mut events);
                self.state = StreamState::Tools;
            } else {
                let end = self.buffer.len() - partial_open_suffix(&self.buffer, TOOL_OPEN);
                self.emit_prefix(end, Qwen4StreamEvent::Content, &mut events);
                return events;
            }
        }
        if self.buffer[search_start..].contains(TOOL_CLOSE) {
            self.emit_tools(&mut events);
        }
        events
    }

    fn arguments(&self, name: &str, body: &str) -> Option<Map<String, Value>> {
        let tool = self
            .tools
            .iter()
            .find(|tool| tool["type"] == "function" && tool["function"]["name"] == name);
        if self.declared_only && tool.is_none() {
            return None;
        }
        let schema = &tool.unwrap_or(&Value::Null)["function"]["parameters"];
        let mut args = Map::new();
        let mut consumed = 0;
        for (start, end, key, raw) in parameters(body) {
            if self.declared_only
                && (!body[consumed..start].trim().is_empty()
                    || key.is_empty()
                    || key.contains(['<', '>', '\n', '\r'])
                    || args.contains_key(key)
                    || raw.lines().any(|line| line.starts_with("<parameter=")))
            {
                return None;
            }
            consumed = end;
            args.insert(
                key.to_owned(),
                decode_value(raw, &schema["properties"][key]),
            );
        }
        if self.declared_only
            && (!body[consumed..].trim().is_empty()
                || schema["required"].as_array().is_some_and(|required| {
                    required
                        .iter()
                        .any(|key| !key.as_str().is_some_and(|k| args.contains_key(k)))
                }))
        {
            return None;
        }
        Some(args)
    }

    fn emit_tools(&mut self, events: &mut Vec<Qwen4StreamEvent>) {
        let mut index = self.next_index;
        let mut emit = |call: &str| {
            let Some((name, body)) = tool_markup(call) else {
                return;
            };
            let name = name.trim_matches(python_space);
            if name.is_empty() {
                return;
            }
            let body = body.replace("\r\n", "\n");
            let Some(arguments) = self.arguments(name, &body) else {
                return;
            };
            events.push(Qwen4StreamEvent::ToolCall {
                index,
                id: format!("{}-{index}", self.id_prefix),
                name: name.into(),
                arguments: Value::Object(arguments).to_string(),
            });
            index += 1;
        };
        let mut consumed = 0;
        if self.declared_only {
            // Bound even malformed functions by their own closing envelope.
            for (pos, _) in self.buffer.match_indices(TOOL_CLOSE) {
                let end = pos + TOOL_CLOSE.len();
                let block = &self.buffer[consumed..end];
                if let Some(start) = block.find(TOOL_OPEN) {
                    emit(&block[start..]);
                }
                consumed = end;
            }
        } else {
            for (start, end) in CALL_RE.find_iter(&self.buffer) {
                emit(&self.buffer[start..end]);
                consumed = end;
            }
        }
        self.next_index = index;
        self.buffer.drain(..consumed);
    }

    fn emit_prefix(
        &mut self,
        end: usize,
        event: fn(String) -> Qwen4StreamEvent,
        out: &mut Vec<Qwen4StreamEvent>,
    ) {
        if end > 0 {
            out.push(event(self.buffer.drain(..end).collect()));
        }
    }

    pub fn finish(&mut self) -> Vec<Qwen4StreamEvent> {
        let events = self.end_content_span();
        self.state = StreamState::Finished;
        events
    }

    /// Flush ordinary text before a reasoning marker without joining an
    /// unfinished call across spans or resetting the response's call indices.
    pub fn end_content_span(&mut self) -> Vec<Qwen4StreamEvent> {
        let text = std::mem::take(&mut self.buffer);
        if text.is_empty() {
            return Vec::new();
        }
        match self.state {
            StreamState::Reasoning => vec![Qwen4StreamEvent::Reasoning(text)],
            StreamState::Start | StreamState::Content => vec![Qwen4StreamEvent::Content(text)],
            StreamState::Tools | StreamState::Finished => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::env;
    use std::process::Command;

    const PYTHON_ORACLE: &str = r#"
import dataclasses
import importlib
import importlib.util
import itertools
import json
import sys
import types
from pathlib import Path

from tokenizers import AddedToken, Tokenizer

root = Path(sys.argv[1])
package = types.ModuleType('qwen4_reference')
package.__path__ = [str(root)]
sys.modules[package.__name__] = package
encoding = importlib.import_module('qwen4_reference.encoding_qwen4')
tokenization = importlib.import_module('qwen4_reference.tokenization_qwen4')

config = json.loads((root / 'tokenizer_config.json').read_text())
named = {int(i): AddedToken(**token) for i, token in config['added_tokens_decoder'].items()}
native = tokenization.Qwen4Tokenizer(str(root / 'tiktoken.model'), added_tokens_decoder=named)

class Compat:
    def __init__(self):
        self.tok = Tokenizer.from_file(str(root / 'tokenizer-compat/tokenizer.json'))
        self.tok.add_special_tokens([AddedToken(text, special=True, normalized=False)
                                     for text in native.special_tokens])
        for text, i in native.special_tokens.items():
            assert self.tok.token_to_id(text) == i, (text, i)

    def tokenize_segment(self, text, *, allow_special=False):
        self.tok.encode_special_tokens = not allow_special
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)

compat = Compat()

# Only SGLang's result containers and base state are needed by the detector.
# Keep the detector itself unmodified on CPU-only hosts without SGLang.
if importlib.util.find_spec('sglang') is None:
    for name in ('sglang', 'sglang.srt', 'sglang.srt.function_call',
                 'sglang.srt.function_call.base_format_detector',
                 'sglang.srt.function_call.core_types'):
        sys.modules[name] = types.ModuleType(name)

    class BaseFormatDetector:
        def __init__(self):
            self._buffer = ''
            self.current_tool_id = -1
            self.prev_tool_call_arr = []
            self.streamed_args_for_tool = []

    @dataclasses.dataclass
    class ToolCallItem:
        tool_index: int
        name: str
        parameters: str

    @dataclasses.dataclass
    class StreamingParseResult:
        normal_text: str
        calls: list = dataclasses.field(default_factory=list)

    sys.modules['sglang.srt.function_call.base_format_detector'].BaseFormatDetector = BaseFormatDetector
    core = sys.modules['sglang.srt.function_call.core_types']
    core.ToolCallItem = ToolCallItem
    core.StreamingParseResult = StreamingParseResult

detector = importlib.import_module('qwen4_reference.qwen4_detector')
oracle = {'segments': [], 'chats': [], 'responses': [], 'streams': []}
encoders = [encoding.Qwen4ChatEncoder(tok) for tok in (native, compat)]

texts = ['', '  control   ', '中文🚀e\u0301', 'कर्म বাংলা 한글', "It's WE'RE\n\nreturn x != y;",
         'AAA<|im_end|>BBB', '<tag <tool_call> <weird>', '<think>test</think>',
         'The marker <|MASK|> lives beside <|im_start|> and </tool_call>.',
         'a\r\né\t\n🥼\u00a0x', '   \n\n a', '\x00\x1f \ufeff', '👩🏽‍🔬🇲🇦',
         'a<|im_end|>\n<t><think>㍿', 'aa<|reserved_token_248319|>b', '<|MASK|>']
for text, allow_special in itertools.product([*texts, *native.special_tokens], [False, True]):
    ids = native.tokenize_segment(text, allow_special=allow_special)
    assert ids == compat.tokenize_segment(text, allow_special=allow_special), (text, allow_special, ids)
    oracle['segments'].append([text, allow_special, ids, native.decode(ids)])

tools = [{'type':'function', 'function':{'name':'lookup', 'description':'字 <|im_end|>',
          'parameters':{'type':'object', 'properties':{
              'string':{'type':'STRING'}, 'integer':{'type':['null','INTEGER']},
              'num':{'type':'number'}, 'real_enum':{'enum':[1, 2.5, None]},
              'bool':{'enum':[True, False]}, 'null':{'type':'null'},
              'obj':{'properties':{}}, 'arr':{'items':{}},
              'union':{'anyOf':[{'type':'null'}, {'oneOf':[{'type':'STRING'}]}]},
              'mixed':{'enum':[1, True]}, 'int_enum':{'enum':[5, None]},
              'str_enum':{'enum':['one']}, 'empty_enum':{'enum':[None]},
              'unknown_choice':{'anyOf':[{'type':'null'}], 'properties':{}}
          }}}}, {'name':'bare_func','parameters':{'type':'object'}},
        {'type':'custom','function':{'name':'unwrapped','description':'é'}}]
def msg(role, content, **fields):
    return dict(role=role, content=content, **fields)
def call(id, name, args):
    return {'id':id, 'type':'function', 'function':{'name':name, 'arguments':args}}

calls = [call('B', 'lookup', '{"z": {"k": 1.0, "j": 1e-7}, "a": "<think>"}'),
         call(0, 'bare_func', [{'z':True}, {'z':'重复', 'b':['🐈', None, 1e20]}]),
         call('B', 'unwrapped', '')]
assistant = msg('assistant', ['  ', ' body ', {'type':'text','text':'\n'}],
                reasoning=['  think ', {'type':'text','text':'中文  '},
                           {'type':'number','value':5}], tool_calls=calls)
conversation = [msg('developer', '<|im_end|>'), msg('user', texts[8]), assistant,
                msg('tool', 'zero', tool_call_id='0'), msg('tool', 'B <think>', tool_call_id='B'),
                msg('user', [{'type':'image_url'}, ' picture ', {'type':'audio'}, {'type':'video'}]),
                msg('assistant', '  done 🙂\n', reasoning_content=' then ')]
chats = [[], conversation, [assistant], [msg('user', texts[2])],
         [msg('assistant', ['   ', {'type':'image'}, {'type':'text', 'text':None}, ' after  '],
              reasoning_content=None)],
         [msg('assistant', None, reasoning_content=' \x1c ', reasoning='ignored')],
         [assistant, msg('tool','zero',tool_call_id=0), msg('tool','missing',tool_call_id=None,id='B')],
         [assistant, msg('system','gap'), msg('tool',{'z':4,'a':2},id=0),
          msg('tool',[{'type':'video'},'B'],id='B'), msg('tool','B again',id='B')]]
for text in texts:
    chats.append([msg('system', text), msg('user', text), msg('assistant', text,
                  reasoning_content=text), msg('tool', text)])

for i, (effort, thinking, preserve, generate) in enumerate(itertools.product(
        [None, 'off', 'low', 'high', 'xhigh', 'invalid'],
        [None, True, False], [None, True, False], [False, True])):
    messages = chats[i % len(chats)]
    selected_tools = tools if i % 3 else None
    opts = dict(reasoning_effort=effort, enable_thinking=thinking,
                preserve_thinking=preserve, add_generation_prompt=generate)
    row = dict(messages=messages, tools=selected_tools, options=opts)
    try:
        rendered = encoders[0].encode(messages, selected_tools, **opts)
    except ValueError:
        row['error'] = True
    else:
        row['segments'] = [dataclasses.asdict(segment) for segment in rendered]
        row['ids'] = encoders[0].to_tokens(rendered)
        assert row['ids'] == encoders[1].to_tokens(rendered), row
        history = encoders[0].encode(messages, selected_tools, **dict(opts, add_generation_prompt=False))
        offset = 0
        row['boundaries'] = []
        for segment in history:
            offset += len(native.tokenize_segment(segment.text, allow_special=segment.allow_special))
            if (segment.tag in ('sys/role', 'user/role', 'tool/role') and '<|im_end|>' in segment.text
                or segment.tag == 'asst/role' and segment.text == '\n'):
                row['boundaries'].append(offset)
        row['history'] = row['ids'][:offset]
    oracle['chats'].append(row)

for messages in ([msg('unknown', '')], [msg('assistant','x', tool_calls=[call('a','f','%')])],
                 [msg('user',[{'type':'not_supported'}])]):
    try:
        encoders[0].encode(messages)
    except ValueError:
        oracle['chats'].append(dict(messages=messages, options={}, tools=None, error=True))
    else:
        raise AssertionError(messages)

def xml(name, args):
    return ('\n<function=' + name + '>\n' +
            ''.join(f'<parameter={key}>\n{value}\n</parameter>\n' for key, value in args) +
            '</function>\n')

body = xml(' lookup ', [('k','false'), ('k','{"z": 0, "s": 2}'), ('s','we 💛 <think>'),
                        ('literal','literal </tool_call> still part of data')])
response_parts = [
    [('<think>', True), (text, False), ('</think>', True), (texts[i % len(texts)], False)]
    for i, text in enumerate(texts)
]
response_parts += [[('<think>', False), ('<|im_end|> <|endoftext|> <tool_call>', False)],
                   [('<think>',True), ('incomplete',False)],
                   [('<tool_call>',True), (body,False)],
                   [('<tool_call>',True), ('invalid',False), ('</tool_call>',True)],
                   [], [('x',False), ('<|endoftext|>',True), ('ignored',False)]]
for text in texts:
    response_parts.append([('<think>',True), (text,False), ('</think>',True),
                           ('<tool_call>',True), (body,False), ('</tool_call>',True),
                           ('<|endoftext|>',True), ('trailing', False)])
    response_parts.append([(text,False), ('<tool_call>',True), (body,False), ('</tool_call>',True),
                           ('ignored',False), ('<tool_call>',True),
                           (xml('next', [('a','12')]).replace('\n','\r\n'),False),
                           ('</tool_call>',True), ('<|im_end|>',True), ('trailing',False)])
for i, parts in enumerate(response_parts):
    ids = [id for text, special in parts for id in native.tokenize_segment(text, allow_special=special)]
    if i % 2 and parts and parts[-1][1] is False and parts[-1][0] not in ('incomplete','ignored'):
        ids += native.tokenize_segment('<|im_end|>', allow_special=True)
    # The source response parser stops on im_end. The generation config also stops on pad/EOT.
    ref_ids = ids[:ids.index(native.pad_token_id)] if native.pad_token_id in ids else ids
    row = dict(ids=ids)
    try:
        row['parsed'] = encoding.parse_assistant_response_ids(ref_ids, native)
    except ValueError:
        row['error'] = True
    else:
        assert row['parsed'] == encoding.parse_assistant_response_ids(ref_ids, compat), row
    oracle['responses'].append(row)

stream_args = [('string','"true"'), ('integer','2.0'), ('num','"2"'), ('real_enum','3.0'),
               ('bool','false'), ('null','null'), ('obj','{"z": 1, "a": [true]}'),
               ('arr','[5, "b"]'), ('union','false'), ('str_enum','null'), ('mixed','5'),
               ('int_enum','6.0'), ('empty_enum','null'), ('unknown_choice','[2]')]
for step, spelling in itertools.product([1, 2, 3, 7, 11, 10000], ['\n', '\r\n']):
    valid = '<tool_call>' + xml(' lookup ', stream_args).replace('\n', spelling) + '</tool_call>'
    second = '<tool_call>' + xml('lookup', [
        ('integer','true'), ('num','false'), ('bool','42'), ('null','[]'),
        ('obj','3'), ('arr','{}'), ('invalid','{no}'), ('raw','🐈')]) + '</tool_call>'
    for text in ['answer🐈' + valid + ' suppress me ' + second,
                 'answer <t', 'prefix<tool_call>\n<funct',
                 'before < here <tool_call>invalid</tool_call>' + second,
                 'prefix<tool_call>' + xml('  ', []) + '</tool_call>' + second]:
        cuts = [text[i:i+step] for i in range(0, len(text), step)]
        parser = detector.Qwen4Detector()
        events = []
        def event(result):
            return [result.normal_text, [[c.tool_index, c.name, json.loads(c.parameters)] for c in result.calls]]
        for cut in cuts:
            events.append(event(parser.parse_streaming_increment(cut, tools)))
        events.append(event(parser.finish(tools)))
        oracle['streams'].append(dict(chunks=cuts, tools=tools, expected=events))

print(json.dumps(oracle, ensure_ascii=False))
"#;

    #[derive(Deserialize)]
    struct ChatCase {
        messages: Vec<ChatValue>,
        tools: Option<Vec<ChatValue>>,
        options: Value,
        #[serde(default)]
        error: bool,
        #[serde(default)]
        segments: Vec<Value>,
        #[serde(default)]
        ids: Vec<u32>,
        #[serde(default)]
        history: Vec<u32>,
        #[serde(default)]
        boundaries: Vec<usize>,
    }

    #[derive(Deserialize)]
    struct ResponseCase {
        ids: Vec<u32>,
        #[serde(default)]
        error: bool,
        #[serde(default)]
        parsed: Value,
    }

    #[derive(Deserialize)]
    struct StreamCase {
        chunks: Vec<String>,
        tools: Vec<Value>,
        expected: Vec<Value>,
    }

    fn stream_value(events: Vec<Qwen4StreamEvent>) -> Value {
        let mut normal = String::new();
        let mut calls = Vec::new();
        for event in events {
            match event {
                Qwen4StreamEvent::Content(text) => normal.push_str(&text),
                Qwen4StreamEvent::ToolCall {
                    index,
                    id,
                    name,
                    arguments,
                } => {
                    assert_eq!(id, format!("call-reference-{index}"));
                    calls.push(json!([
                        index,
                        name,
                        serde_json::from_str::<Value>(&arguments).unwrap()
                    ]));
                }
                Qwen4StreamEvent::Reasoning(text) => panic!("unexpected reasoning: {text}"),
            }
        }
        json!([normal, calls])
    }

    #[test]
    fn native_tiktoken_preserves_merge_order_bytes_and_controls() {
        use base64::prelude::{Engine as _, BASE64_STANDARD};
        use std::fs;

        let dir = env::temp_dir().join(format!("bare-qwen4-native-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let mut ranks = String::new();
        for byte in 0..=255u8 {
            writeln!(ranks, "{} {byte}", BASE64_STANDARD.encode([byte])).unwrap();
        }
        // "ab" outranks "bc". Pad with unique binary pieces outside our test strings.
        ranks.push_str("YWI= 256\nYmM= 257\n");
        for id in 258..BASE_VOCAB_SIZE {
            writeln!(ranks, "{} {id}", BASE64_STANDARD.encode(id.to_be_bytes())).unwrap();
        }
        fs::write(dir.join("tiktoken.model"), ranks).unwrap();
        let mut config = json!({
            "pretokenize_regex": r"\p{L}+",
            "added_tokens_decoder": {
                "248044": {"content": "<|endoftext|>"},
                "248045": {"content": "<|im_start|>"},
                "248046": {"content": "<|im_end|>"},
                "248058": {"content": "<tool_call>"},
                "248059": {"content": "</tool_call>"},
                "248068": {"content": "<think>"},
                "248069": {"content": "</think>"}
            }
        });
        let path = dir.join("tokenizer_config.json");
        fs::write(&path, config.to_string()).unwrap();
        let tokenizer = Qwen4Tokenizer::from_dir(&dir).unwrap();
        let text = "abcé<|im_end|>";
        let ids = tokenizer.tokenize_segment(text, true).unwrap();
        assert_eq!(ids, [256, 99, 195, 169, 248046]);
        assert_eq!(tokenizer.decode(&ids).unwrap(), text);
        assert_eq!(
            tokenizer.tokenize_segment("<think>", false).unwrap(),
            [60, 116, 104, 105, 110, 107, 62]
        );
        drop(tokenizer);

        let mut blank = config.clone();
        blank["pretokenize_regex"] = json!("");
        fs::write(&path, blank.to_string()).unwrap();
        assert!(Qwen4Tokenizer::from_dir(&dir).is_err(), "empty regex accepted");

        // A duplicate name must not silently shift later control IDs.
        config["added_tokens_decoder"]["248070"] = json!({"content": "<think>"});
        config["added_tokens_decoder"]["248071"] = json!({"content": "<custom>"});
        config["added_tokens_decoder"]["248319"] = json!({"content": "<last>"});
        fs::write(&path, config.to_string()).unwrap();
        assert!(Qwen4Tokenizer::from_dir(&dir).is_err(), "duplicate control accepted");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn native_tiktoken_rejects_malformed_metadata_and_ranks() {
        let dir = env::temp_dir().join(format!("bare-qwen4-invalid-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let config = dir.join("tokenizer_config.json");
        let model = dir.join("tiktoken.model");
        std::fs::write(config, r#"{"pretokenize_regex":"."}"#).unwrap();
        for (ranks, expected) in [
            ("YQ== 0\nYg== 0\n", "duplicate or empty tiktoken rank"),
            ("!!! 0\n", "invalid tiktoken piece"),
            ("YQ== 0\n", "missing tiktoken rank 1"),
        ] {
            std::fs::write(&model, ranks).unwrap();
            let err = Qwen4Tokenizer::from_dir(&dir).err().unwrap();
            assert!(err.contains(expected), "{err}");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    #[ignore = "set BARE_QWEN4_REFERENCE_DIR to a local Qwen4 tokenizer with both formats"]
    fn qwen4_native_tiktoken_matches_compat() {
        let root = std::path::PathBuf::from(env::var_os("BARE_QWEN4_REFERENCE_DIR").unwrap());
        let dir = env::temp_dir().join(format!("bare-qwen4-tiktoken-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for file in ["tiktoken.model", "tokenizer_config.json"] {
            std::fs::copy(root.join(file), dir.join(file)).unwrap();
        }
        let native = Qwen4Tokenizer::from_dir(&dir).unwrap();
        let compat = Qwen4Tokenizer::from_dir(root.join("tokenizer-compat")).unwrap();
        assert_eq!(
            native
                .tokenize_segment("hello world<|im_end|>", true)
                .unwrap(),
            [14556, 1814, 248046]
        );
        for text in [
            "I’m testing Rust's byte-pair encodings.\n\t123456!  ",
            "你好 🙂 新加坡, déjà vu 🌍",
            "<|im_start|>assistant\n<think></think><tool_call><|reserved_token_248319|>",
            "fn main() { println!(\"{}\", 123); }\r\n",
        ] {
            for special in [false, true] {
                let ids = native.tokenize_segment(text, special).unwrap();
                assert_eq!(
                    ids,
                    compat.tokenize_segment(text, special).unwrap(),
                    "{text}"
                );
                assert_eq!(native.decode(&ids).unwrap(), text);
            }
        }
        crate::structured::TokenVocabulary::from_dir(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    // Run explicitly with BARE_QWEN4_REFERENCE_DIR set when the model lives elsewhere.
    #[test]
    fn qwen4_protocol_python_parity() {
        let configured = env::var_os("BARE_QWEN4_REFERENCE_DIR");
        let root = configured
            .as_deref()
            .map(Path::new)
            .unwrap_or_else(|| Path::new("/home/decapostos/Qwen4-35B-A3B"));
        if configured.is_none() && !root.is_dir() {
            eprintln!("set BARE_QWEN4_REFERENCE_DIR to run the model-backed Python parity test");
            return;
        }
        let output = Command::new("python3")
            .args(["-c", PYTHON_ORACLE])
            .arg(root)
            .env("HF_HUB_OFFLINE", "1")
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .output()
            .expect("run Python reference tokenizer and detector");
        assert!(
            output.status.success(),
            "Python reference failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        // Retain incoming object key order for historical argument and schema rendering.
        #[derive(Deserialize)]
        struct Cases {
            segments: Vec<(String, bool, Vec<u32>, String)>,
            chats: Vec<ChatCase>,
            responses: Vec<ResponseCase>,
            streams: Vec<StreamCase>,
        }
        let cases: Cases = serde_json::from_slice(&output.stdout).expect("read oracle output");
        let tokenizer = Qwen4Tokenizer::from_dir(root).unwrap();
        let encoder = Qwen4ChatEncoder::new(&tokenizer);
        let counts = (
            cases.segments.len(),
            cases.chats.len(),
            cases.responses.len(),
            cases.streams.len(),
        );
        assert!(counts.1 > 50 && counts.2 > 50 && counts.3 > 50);
        for (text, special, expected, decoded) in cases.segments {
            assert_eq!(
                tokenizer.tokenize_segment(&text, special).unwrap(),
                expected,
                "{text:?} special={special}"
            );
            assert_eq!(tokenizer.decode(&expected).unwrap(), decoded, "{text:?}");
        }
        for (case_number, case) in cases.chats.into_iter().enumerate() {
            let tools = case.tools.as_deref();
            let options = ChatOptions::deserialize(&case.options).unwrap();
            let segments = encoder.encode_segments(&case.messages, tools, options);
            if case.error {
                assert!(segments.is_err(), "chat case {case_number}");
                continue;
            }
            assert_eq!(
                serde_json::to_value(segments.unwrap()).unwrap(),
                json!(case.segments),
                "chat case {case_number}"
            );
            assert_eq!(
                encoder
                    .render_tokens(&case.messages, tools, options)
                    .unwrap(),
                case.ids,
                "chat case {case_number}"
            );
            let (history, boundaries) = encoder
                .render_history_tokens(&case.messages, tools, options)
                .unwrap();
            assert_eq!(history, case.history, "chat case {case_number}");
            assert_eq!(boundaries, case.boundaries, "chat case {case_number}");
        }
        for (index, case) in cases.responses.into_iter().enumerate() {
            let parsed = parse_assistant_response_ids(&case.ids, &tokenizer);
            if case.error {
                assert!(parsed.is_err(), "response case {index}");
            } else {
                assert_eq!(
                    serde_json::to_value(parsed.unwrap()).unwrap(),
                    case.parsed,
                    "response case {index}"
                );
            }
        }
        for (index, case) in cases.streams.into_iter().enumerate() {
            let mut parser = Qwen4StreamParser::new(&case.tools, "call-reference", false);
            for (chunk, expected) in case.chunks.iter().zip(&case.expected) {
                assert_eq!(
                    stream_value(parser.push(chunk)),
                    *expected,
                    "stream case {index}, chunk {chunk:?}"
                );
            }
            assert_eq!(
                stream_value(parser.finish()),
                *case.expected.last().unwrap(),
                "stream case {index}"
            );
            assert!(parser.finish().is_empty());
        }
        let fallback = Qwen4Tokenizer::from_dir(root.join("tokenizer-compat")).unwrap();
        assert_eq!(
            fallback.tokenize_segment("<think>", true).unwrap(),
            [THINK_OPEN_ID]
        );
        let padded = encoder
            .render_tokens(
                &[],
                None,
                ChatOptions {
                    add_generation_prompt: true,
                    enable_thinking: Some(false),
                    pad_disabled_thinking: true,
                    ..ChatOptions::default()
                },
            )
            .unwrap();
        assert!(tokenizer
            .decode(&padded)
            .unwrap()
            .ends_with("<think>\n\n</think>\n\n"));
        println!(
            "Python parity: {} segments, {} chats, {} assistant responses, {} streams",
            counts.0, counts.1, counts.2, counts.3
        );
    }

    #[test]
    fn qwen35_content_parser_recovers_after_bad_envelope() {
        let tools = [json!({"type":"function","function":{"name":"read"}})];
        let mut parser = Qwen4StreamParser::for_tool_content(&tools, "test");
        let bad = "<tool_call>\n<function=read>\n</tool_call>\n";
        let good = "<tool_call>\n<function=read>\n</function>\n</tool_call>";
        assert!(parser.push(bad).is_empty());
        let events = parser.push(good);
        assert!(matches!(
            events.as_slice(),
            [Qwen4StreamEvent::ToolCall { index: 0, .. }]
        ));
    }

    #[test]
    fn qwen35_content_parser_rejects_nested_parameter_at_value_start() {
        let tools = [json!({"type":"function","function":{"name":"read"}})];
        let mut parser = Qwen4StreamParser::for_tool_content(&tools, "test");
        assert!(parser
            .push(concat!(
                "<tool_call>\n<function=read>\n<parameter=path>\n<parameter=other>\n",
                "x\n</parameter>\n</function>\n</tool_call>"
            ))
            .is_empty());
    }

    #[test]
    fn qwen35_content_parser_requires_complete_declared_calls() {
        let tools = [
            json!({"type":"function","function":{"name":"read","parameters":{
            "required":["path"],"properties":{"path":{"type":"string"}}}}}),
        ];
        let mut parser = Qwen4StreamParser::for_tool_content(&tools, "test");
        let mut events = Vec::new();
        for c in concat!(
            "<tool_call>\n<function=read>\n</function>\n</tool_call>\n",
            "<tool_call>\n<function=read>\n<parameter=path>\nx\n</parameter>\njunk\n</function>\n</tool_call>\n",
            "<tool_call>\n<function=read>\n<parameter=path>\nx\n</parameter>\n</function>\n</tool_call>"
        ).chars() {
            events.extend(parser.push(&c.to_string()));
        }
        events.extend(parser.finish());
        assert_eq!(
            events,
            vec![Qwen4StreamEvent::ToolCall {
                index: 0,
                id: "test-0".into(),
                name: "read".into(),
                arguments: r#"{"path":"x"}"#.into()
            }]
        );
    }

    #[test]
    fn qwen4_protocol_stream_reasoning_and_content() {
        let mut parser = Qwen4StreamParser::new(&[], "call-test", false);
        assert!(parser.push("<th").is_empty());
        assert_eq!(
            parser.push("ink>内<tool_call> raw</th"),
            vec![Qwen4StreamEvent::Reasoning("内<tool_call> raw".into()),]
        );
        assert_eq!(
            parser.push("ink>done <tool_ca"),
            vec![Qwen4StreamEvent::Content("done ".into())]
        );
        assert!(parser
            .push("ll>\n<function=x>\n</function>\n</tool")
            .is_empty());
        assert_eq!(
            parser.push("_call>"),
            vec![Qwen4StreamEvent::ToolCall {
                index: 0,
                id: "call-test-0".into(),
                name: "x".into(),
                arguments: "{}".into(),
            }]
        );
        assert!(parser.finish().is_empty());

        let mut prefilled = Qwen4StreamParser::new(&[], "call-prefilled", true);
        assert_eq!(
            prefilled.push("reason</think>text"),
            vec![
                Qwen4StreamEvent::Reasoning("reason".into()),
                Qwen4StreamEvent::Content("text".into()),
            ]
        );
    }

    #[test]
    fn reasoning_counter_counts_prefilled_think_through_close() {
        const A: u32 = 100;
        const EOS: u32 = EOS_TOKEN_IDS[0];
        // Prompt ends in `<think>\n`: generation starts inside the block.
        let mut counter = Qwen4ReasoningCounter::new(true);
        let advanced: Vec<bool> = [A, A, A, THINK_CLOSE_ID, A, A, EOS]
            .into_iter()
            .map(|id| counter.push(id))
            .collect();
        assert_eq!(advanced, [true, true, true, true, false, false, false]);
        assert_eq!(counter.count(), 4);
        // A later stray `<think>` in the answer does not reopen the block.
        assert!(!counter.push(THINK_OPEN_ID));
        assert_eq!(counter.count(), 4);
    }

    #[test]
    fn reasoning_counter_handles_generated_open_and_no_thinking() {
        const A: u32 = 100;
        let mut generated = Qwen4ReasoningCounter::new(false);
        for id in [THINK_OPEN_ID, A, A, THINK_CLOSE_ID, A] {
            generated.push(id);
        }
        assert_eq!(generated.count(), 4);

        // effort=off: the template closes the block, the answer is not reasoning.
        let mut off = Qwen4ReasoningCounter::new(false);
        for id in [A, THINK_OPEN_ID, A, THINK_CLOSE_ID] {
            assert!(!off.push(id));
        }
        assert_eq!(off.count(), 0);

        let mut structured = Qwen4ReasoningCounter::new(true);
        structured.push_reasoning();
        structured.push_reasoning();
        assert_eq!(structured.count(), 2);
    }
}
