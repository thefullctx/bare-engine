use std::collections::BTreeMap;
use std::path::Path;

use serde_json::Value;
use tokenizers::Tokenizer;

mod qwen35_chat;
pub use qwen35_chat::Qwen35ChatTemplate;

pub const TOK_MSG_USER: u32 = 200000;
pub const TOK_MSG_MODEL: u32 = 200001;
pub const TOK_MSG_SYSTEM: u32 = 200002;
pub const TOK_MSG_TOOL: u32 = 200003;
pub const TOK_CONTENT_TEXT: u32 = 200004;
pub const TOK_END_SAMPLING: u32 = 200006;
pub const TOK_CONTENT_THINKING: u32 = 200008;
pub const TOK_END_MESSAGE: u32 = 200010;
pub const TOK_CONTENT_TOOL_JSON: u32 = 200049;

pub struct BareTokenizer {
    inner: Tokenizer,
}

/// Inverse of the GPT-2 ByteLevel byte-to-character alphabet.
pub(crate) fn byte_level_alphabet() -> &'static BTreeMap<char, u8> {
    static ALPHABET: std::sync::LazyLock<BTreeMap<char, u8>> = std::sync::LazyLock::new(|| {
        let mut next = 256;
        (0..=255u8).map(|byte| {
            let code = if matches!(byte, 33..=126 | 161..=172 | 174..=255) {
                u32::from(byte)
            } else {
                next += 1;
                next - 1
            };
            (char::from_u32(code).unwrap(), byte)
        }).collect()
    });
    &ALPHABET
}

impl BareTokenizer {
    pub fn from_dir(model_dir: impl AsRef<Path>) -> Result<Self, String> {
        let path = model_dir.as_ref().join("tokenizer.json");
        let inner = Tokenizer::from_file(&path)
            .map_err(|e| format!("failed to load {}: {e}", path.display()))?;
        Ok(Self { inner })
    }

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, String> {
        let enc = self
            .inner
            .encode(text, add_special_tokens)
            .map_err(|e| format!("tokenizer encode error: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, String> {
        self.inner
            .decode(ids, skip_special_tokens)
            .map_err(|e| format!("tokenizer decode error: {e}"))
    }

    /// Native tokenizer deltas. For exact ByteLevel field boundaries, including
    /// a trailing replacement character, use `byte_level_decoder` and `finish`.
    pub fn incremental_decoder(&self) -> impl FnMut(u32) -> Result<Option<String>, String> + '_ {
        let mut stream = self.inner.decode_stream(false);
        move |id| stream.step(id).map_err(|e| format!("tokenizer decode error: {e}"))
    }

    /// Incremental ByteLevel decoding with an explicit end-of-field flush.
    pub fn byte_level_decoder(&self) -> Result<ByteLevelDecoder<'_>, String> {
        if !matches!(self.inner.get_decoder(), Some(tokenizers::decoders::DecoderWrapper::ByteLevel(_))) {
            return Err("text streaming requires a ByteLevel tokenizer decoder".into());
        }
        Ok(ByteLevelDecoder { tokenizer: self, stream: ByteLevelStream::default() })
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    /// Validate the prefix of head rows that may be sampled or embedded,
    /// including added tokens. A count alone cannot detect holes in token IDs.
    pub fn contiguous_vocab_size(&self, head_width: usize) -> Result<usize, String> {
        let mut ids: Vec<_> = self.inner.get_vocab(true).into_values().collect();
        ids.sort_unstable();
        ids.dedup();
        if ids.is_empty() || ids.len() > head_width {
            return Err(format!("tokenizer has {} distinct IDs for {head_width} head rows", ids.len()));
        }
        if let Some((expected, id)) = ids.iter().enumerate().find(|&(i, id)| i != *id as usize) {
            return Err(format!("noncontiguous tokenizer IDs: expected {expected}, found {id}"));
        }
        Ok(ids.len())
    }
}

/// Formats a single-turn chat prompt using Inkling-2-Mini's chat_template.jinja structure.
pub fn format_chat_prompt(system: Option<&str>, user: &str, reasoning_effort: f32) -> String {
    let eff = reasoning_effort.clamp(0.0, 0.99);
    let mut out = String::new();
    if let Some(sys) = system {
        if !sys.is_empty() {
            out.push_str("<|message_system|><|content_text|>");
            out.push_str(sys);
            out.push_str("<|end_message|>");
        }
    }
    out.push_str("<|message_system|><|content_text|>Thinking effort level: ");
    if eff == 0.0 {
        out.push('0');
    } else {
        out.push_str(&format!("{eff}"));
    }
    out.push_str("<|end_message|>");
    out.push_str("<|message_user|><|content_text|>");
    out.push_str(user);
    out.push_str("<|end_message|><|message_model|>");
    if eff == 0.0 {
        out.push_str("<|content_text|>");
    }
    out
}

// Keep in sync with `parse_effort` in crates/bare-server/src/lib.rs (HTTP `reasoning_effort`)
// and the `--reasoning-effort` row in README.md: same names, values and 0.0..=0.99 range.
/// Parses OpenAI/Inkling `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or float `0.0..=0.99`).
/// Defaults to `0.9` per Inkling-2-Mini's official `chat_template.jinja`.
pub fn parse_reasoning_effort_str(s: &str) -> Result<f32, String> {
    match s.trim() {
        "none" | "off" => Ok(0.0),
        "minimal" => Ok(0.1),
        "low" => Ok(0.2),
        "medium" => Ok(0.7),
        "high" => Ok(0.9),
        "xhigh" | "max" => Ok(0.99),
        other => {
            if let Ok(f) = other.parse::<f32>() {
                if (0.0..=0.99).contains(&f) {
                    return Ok(f);
                }
                return Err(format!("reasoning_effort must be in [0.0, 0.99], got {f}"));
            }
            Err(format!("unknown reasoning_effort: {other}"))
        }
    }
}

pub fn parse_reasoning_effort(val: Option<&Value>) -> Result<f32, String> {
    let Some(v) = val else {
        return Ok(0.9);
    };
    if v.is_null() {
        return Ok(0.9);
    }
    if let Some(s) = v.as_str() {
        return parse_reasoning_effort_str(s);
    }
    if let Some(num) = v.as_f64() {
        let f = num as f32;
        if !(0.0..=0.99).contains(&f) {
            return Err(format!("reasoning_effort must be in [0.0, 0.99], got {f}"));
        }
        return Ok(f);
    }
    Err(format!("invalid reasoning_effort: {v}"))
}

fn canonicalize_json_sorted(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let mut sorted = BTreeMap::new();
            for (k, v) in map {
                sorted.insert(k.clone(), canonicalize_json_sorted(v));
            }
            let mut out = serde_json::Map::new();
            for (k, v) in sorted {
                out.insert(k, v);
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(canonicalize_json_sorted).collect()),
        other => other.clone(),
    }
}

fn emit_thinking_effort(out: &mut String, reasoning_effort: f32) {
    let eff = reasoning_effort.clamp(0.0, 0.99);
    out.push_str("<|message_system|><|content_text|>Thinking effort level: ");
    if eff == 0.0 {
        out.push('0');
    } else {
        out.push_str(&format!("{eff}"));
    }
    out.push_str("<|end_message|>");
}

/// Renders a full multi-turn OpenAI chat conversation (with `tools`, `tool_choice`, `reasoning_effort`,
/// `reasoning_content`, `tool_calls`, and `tool` responses) using Inkling-2-Mini's `chat_template.jinja`.
pub fn render_chat_prompt(
    messages: &[Value],
    tools: Option<&[Value]>,
    tool_choice: Option<&Value>,
    reasoning_effort: f32,
) -> Result<String, String> {
    render_inkling(messages, tools, tool_choice, reasoning_effort, true)
}

/// Renders the committed history without the next assistant's generation marker.
pub fn render_chat_history(
    messages: &[Value],
    tools: Option<&[Value]>,
    tool_choice: Option<&Value>,
    reasoning_effort: f32,
) -> Result<String, String> {
    render_inkling(messages, tools, tool_choice, reasoning_effort, false)
}

fn render_inkling(
    messages: &[Value],
    tools: Option<&[Value]>,
    tool_choice: Option<&Value>,
    reasoning_effort: f32,
    generation_marker: bool,
) -> Result<String, String> {
    let mut out = String::new();
    let disable_tools = tool_choice.and_then(|c| c.as_str()) == Some("none");
    let forced_fn_name = tool_choice
        .and_then(|c| c.get("function"))
        .and_then(|f| f.get("name"))
        .and_then(|n| n.as_str());

    if !disable_tools {
        if let Some(tool_list) = tools {
            if !tool_list.is_empty() {
                let mut specs = Vec::new();
                for tool in tool_list {
                    let fn_obj = tool.get("function").unwrap_or(tool);
                    let name = fn_obj
                        .get("name")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| String::from("tool definition missing function.name"))?;
                    if let Some(req_name) = forced_fn_name {
                        if name != req_name {
                            continue;
                        }
                    }
                    let desc = fn_obj
                        .get("description")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    let params = fn_obj
                        .get("parameters")
                        .cloned()
                        .unwrap_or_else(|| serde_json::json!({}));
                    let ttype = tool
                        .get("type")
                        .and_then(|v| v.as_str())
                        .unwrap_or("function");
                    let spec = canonicalize_json_sorted(&serde_json::json!({
                        "description": desc,
                        "name": name,
                        "parameters": params,
                        "type": ttype,
                    }));
                    specs.push(spec);
                }
                if !specs.is_empty() {
                    let json_str = serde_json::to_string(&Value::Array(specs))
                        .map_err(|e| format!("tool serialize error: {e}"))?;
                    out.push_str("<|message_system|>tool_declare<|content_xml|>");
                    out.push_str(&json_str);
                    out.push_str("<|end_message|>");
                }
            }
        }
    }

    let mut effort_emitted = false;
    for msg in messages {
        let role = msg
            .get("role")
            .and_then(|r| r.as_str())
            .ok_or_else(|| String::from("message missing role"))?;
        let base_rtok = match role {
            "user" => "<|message_user|>",
            "assistant" => "<|message_model|>",
            "system" => "<|message_system|>",
            "tool" => "<|message_tool|>",
            other => return Err(format!("unknown message role: {other}")),
        };
        if !effort_emitted && role != "system" {
            emit_thinking_effort(&mut out, reasoning_effort);
            effort_emitted = true;
        }

        let mut rtok = String::from(base_rtok);
        if role == "tool" {
            if let Some(name) = msg.get("name").and_then(|v| v.as_str()) {
                if !name.is_empty() {
                    rtok.push_str(name);
                }
            } else if let Some(tc_id) = msg.get("tool_call_id").and_then(|v| v.as_str()) {
                'outer: for prev in messages {
                    if prev.get("role").and_then(|r| r.as_str()) == Some("assistant") {
                        if let Some(tcs) = prev.get("tool_calls").and_then(|v| v.as_array()) {
                            for tc in tcs {
                                if tc.get("id").and_then(|v| v.as_str()) == Some(tc_id) {
                                    if let Some(fname) = tc
                                        .get("function")
                                        .and_then(|f| f.get("name"))
                                        .and_then(|n| n.as_str())
                                    {
                                        rtok.push_str(fname);
                                        break 'outer;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else if role == "assistant" {
            if let Some(name) = msg.get("name").and_then(|v| v.as_str()) {
                if !name.is_empty() {
                    rtok.push_str(name);
                }
            }
        }

        if role == "assistant" {
            if let Some(rc) = msg.get("reasoning_content").and_then(|v| v.as_str()) {
                if !rc.is_empty() {
                    out.push_str(&rtok);
                    out.push_str("<|content_thinking|>");
                    out.push_str(rc);
                    out.push_str("<|end_message|>");
                }
            }
        }

        let has_tcs = msg
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .is_some_and(|a| !a.is_empty());
        let has_rc = msg
            .get("reasoning_content")
            .and_then(|v| v.as_str())
            .is_some_and(|s| !s.is_empty());

        if let Some(content) = msg.get("content") {
            match content {
                Value::String(s) => {
                    if !s.is_empty() || !(role == "assistant" && (has_tcs || has_rc)) {
                        out.push_str(&rtok);
                        out.push_str("<|content_text|>");
                        out.push_str(s);
                        out.push_str("<|end_message|>");
                    }
                }
                Value::Array(parts) => {
                    for part in parts {
                        if let Some(s) = part.as_str() {
                            out.push_str(&rtok);
                            out.push_str("<|content_text|>");
                            out.push_str(s);
                            out.push_str("<|end_message|>");
                        } else {
                            let ptype = part.get("type").and_then(|t| t.as_str()).unwrap_or("text");
                            match ptype {
                                "text" | "input_text" => {
                                    let txt = part.get("text").and_then(|t| t.as_str()).unwrap_or("");
                                    out.push_str(&rtok);
                                    out.push_str("<|content_text|>");
                                    out.push_str(txt);
                                    out.push_str("<|end_message|>");
                                }
                                "image" | "input_image" | "image_url" => {
                                    out.push_str(&rtok);
                                    out.push_str("<|content_image|><|unused_200054|><|end_message|>");
                                }
                                _ => {}
                            }
                        }
                    }
                }
                Value::Null => {}
                other => {
                    out.push_str(&rtok);
                    out.push_str("<|content_text|>");
                    out.push_str(&other.to_string());
                    out.push_str("<|end_message|>");
                }
            }
        }

        if role == "assistant" {
            if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tcs {
                    let fn_obj = tc.get("function").unwrap_or(tc);
                    let fname = fn_obj
                        .get("name")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| String::from("assistant tool_call missing function.name"))?;
                    let args_val = match fn_obj.get("arguments") {
                        Some(Value::String(s)) => {
                            serde_json::from_str::<Value>(s).unwrap_or_else(|_| serde_json::json!({}))
                        }
                        Some(v) if v.is_object() => v.clone(),
                        _ => serde_json::json!({}),
                    };
                    let sorted_args = canonicalize_json_sorted(&args_val);
                    let call_json = format!(
                        "{{\"name\":{},\"args\":{}}}",
                        serde_json::to_string(fname).unwrap_or_default(),
                        serde_json::to_string(&sorted_args).unwrap_or_else(|_| String::from("{}"))
                    );
                    out.push_str("<|message_model|>");
                    out.push_str(fname);
                    out.push_str("<|content_invoke_tool_json|>");
                    out.push_str(&call_json);
                    out.push_str("<|end_message|>");
                }
            }
            out.push_str("<|content_model_end_sampling|>");
        }
    }

    if !effort_emitted {
        emit_thinking_effort(&mut out, reasoning_effort);
    }

    if generation_marker {
        out.push_str("<|message_model|>");
        if reasoning_effort.clamp(0.0, 0.99) == 0.0 && tools.is_none_or(|list| list.is_empty()) {
            out.push_str("<|content_text|>");
        }
    }
    Ok(out)
}

/// History before the last genuine input turn. A later system reminder still
/// belongs to that turn, and consecutive tool results can share one boundary.
pub fn history_before_last_input(messages: &[Value]) -> Option<&[Value]> {
    let mut last = messages.iter().rposition(|m| matches!(m["role"].as_str(), Some("user" | "tool")))?;
    while last > 0 && messages[last]["role"] == "tool" && messages[last - 1]["role"] == "tool" {
        last -= 1;
    }
    (last > 0).then_some(&messages[..last])
}

pub fn strict_token_prefix(prompt: &[u32], history: &[u32]) -> Option<usize> {
    (!history.is_empty() && history.len() < prompt.len() && prompt.starts_with(history))
        .then_some(history.len())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedDelta {
    Reasoning(String),
    Content(String),
    ToolCall {
        index: usize,
        id: String,
        name: String,
        arguments: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamSpan {
    Idle,
    Thinking,
    Content,
    ToolHeader,
    ToolJson,
}

#[derive(Default)]
struct ByteLevelStream {
    bytes: Vec<u8>,
    text: String,
}

impl ByteLevelStream {
    fn append_piece(&mut self, piece: &str) {
        // ByteLevel falls back to the literal UTF-8 bytes of the *whole*
        // piece if it contains a character outside its byte alphabet.
        let start = self.bytes.len();
        for ch in piece.chars() {
            if let Some(&byte) = byte_level_alphabet().get(&ch) {
                self.bytes.push(byte);
            } else {
                self.bytes.truncate(start);
                self.bytes.extend_from_slice(piece.as_bytes());
                break;
            }
        }
        let mut rest = self.bytes.as_slice();
        while !rest.is_empty() {
            match std::str::from_utf8(rest) {
                Ok(text) => {
                    self.text.push_str(text);
                    rest = &[];
                }
                Err(err) => {
                    let (valid, invalid) = rest.split_at(err.valid_up_to());
                    self.text.push_str(std::str::from_utf8(valid).unwrap());
                    let Some(len) = err.error_len() else {
                        rest = invalid; // incomplete code point, at most three bytes
                        break;
                    };
                    self.text.push('\u{FFFD}');
                    rest = &invalid[len..];
                }
            }
        }
        let consumed = self.bytes.len() - rest.len();
        self.bytes.drain(..consumed);
    }

    fn push(&mut self, piece: &str) -> Option<String> {
        self.append_piece(piece);
        // Preserve the full-span parser's delta boundaries, including its
        // policy of holding a literal or malformed trailing replacement char.
        (self.bytes.is_empty() && !self.text.is_empty() && !self.text.ends_with('\u{FFFD}'))
            .then(|| std::mem::take(&mut self.text))
    }
}

pub struct ByteLevelDecoder<'a> {
    tokenizer: &'a BareTokenizer,
    stream: ByteLevelStream,
}

impl ByteLevelDecoder<'_> {
    /// A complete literal U+FFFD is text; only an incomplete UTF-8 suffix waits.
    pub fn step(&mut self, id: u32) -> Result<String, String> {
        let piece = self.tokenizer.inner.id_to_token(id)
            .ok_or_else(|| format!("unknown ByteLevel token ID {id}"))?;
        self.stream.append_piece(&piece);
        Ok(std::mem::take(&mut self.stream.text))
    }

    /// Match ByteLevel's whole-sequence lossy UTF-8 decode, then start a fresh span.
    pub fn finish(&mut self) -> String {
        let tail = String::from_utf8_lossy(&self.stream.bytes).into_owned();
        self.stream.bytes.clear();
        tail
    }
}

/// Stateful incremental parser for Inkling-2-Mini special token spans:
/// `<|content_thinking|>`, `<|content_text|>`, `<|content_invoke_tool_json|>`, `<|end_message|>`.
pub struct InklingStreamParser {
    span: StreamSpan,
    byte_stream: ByteLevelStream,
    span_tokens: Vec<u32>,
    emitted_bytes: usize,
    tool_count: usize,
    pub saw_tool_call: bool,
}

/// A tool-call ID that no other turn uses, not even one before a restart. Clients replay the
/// calls of many turns in one history and match results to them by ID.
fn next_call_id() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static STARTED: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let started = STARTED.get_or_init(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_nanos() as u64)
    });
    format!("call_bare_{started:016x}{:08x}", NEXT.fetch_add(1, Ordering::Relaxed))
}

impl InklingStreamParser {
    pub fn new(is_chat: bool) -> Self {
        Self::for_prompt(is_chat, &[])
    }

    pub fn for_prompt(is_chat: bool, prompt: &[u32]) -> Self {
        Self {
            span: if is_chat && prompt.last() != Some(&TOK_CONTENT_TEXT) {
                StreamSpan::Idle
            } else {
                StreamSpan::Content
            },
            span_tokens: Vec::new(),
            byte_stream: ByteLevelStream::default(),
            emitted_bytes: 0,
            tool_count: 0,
            saw_tool_call: false,
        }
    }

    /// A tool call is being written.
    pub fn in_tool_call(&self) -> bool {
        matches!(self.span, StreamSpan::ToolHeader | StreamSpan::ToolJson)
    }

    fn flush_text_span(&mut self, tokenizer: &BareTokenizer, out: &mut Vec<ParsedDelta>) {
        if self.span_tokens.is_empty() {
            return;
        }
        let Ok(full) = tokenizer.decode(&self.span_tokens, false) else {
            return;
        };
        if full.ends_with('\u{FFFD}') {
            return;
        }
        if full.len() > self.emitted_bytes {
            let delta = full[self.emitted_bytes..].to_string();
            self.emitted_bytes = full.len();
            if !delta.is_empty() {
                match self.span {
                    StreamSpan::Thinking => out.push(ParsedDelta::Reasoning(delta)),
                    StreamSpan::Content => out.push(ParsedDelta::Content(delta)),
                    _ => {}
                }
            }
        }
    }

    pub fn push_token(&mut self, tok: u32, tokenizer: &BareTokenizer) -> Vec<ParsedDelta> {
        let mut out = Vec::new();
        match tok {
            TOK_CONTENT_THINKING => {
                self.span = StreamSpan::Thinking;
                self.span_tokens.clear();
                self.emitted_bytes = 0;
            }
            TOK_CONTENT_TEXT => {
                self.span = StreamSpan::Content;
                self.span_tokens.clear();
                self.emitted_bytes = 0;
            }
            TOK_MSG_MODEL => {
                self.span = StreamSpan::ToolHeader;
                self.span_tokens.clear();
                self.emitted_bytes = 0;
            }
            TOK_CONTENT_TOOL_JSON => {
                self.span = StreamSpan::ToolJson;
                self.span_tokens.clear();
                self.emitted_bytes = 0;
            }
            TOK_END_MESSAGE => {
                match self.span {
                    StreamSpan::Thinking | StreamSpan::Content => {
                        self.flush_text_span(tokenizer, &mut out);
                    }
                    StreamSpan::ToolJson => {
                        if let Ok(raw) = tokenizer.decode(&self.span_tokens, false) {
                            if let Ok(val) = serde_json::from_str::<Value>(raw.trim()) {
                                let name = val
                                    .get("name")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("")
                                    .to_string();
                                let args_val = val
                                    .get("args")
                                    .or_else(|| val.get("arguments"))
                                    .cloned()
                                    .unwrap_or_else(|| serde_json::json!({}));
                                let arguments = match args_val {
                                    Value::String(s) => s,
                                    other => serde_json::to_string(&other)
                                        .unwrap_or_else(|_| String::from("{}")),
                                };
                                let idx = self.tool_count;
                                self.tool_count += 1;
                                self.saw_tool_call = true;
                                out.push(ParsedDelta::ToolCall {
                                    index: idx,
                                    id: next_call_id(),
                                    name,
                                    arguments,
                                });
                            }
                        }
                    }
                    StreamSpan::Idle | StreamSpan::ToolHeader => {}
                }
                self.span = StreamSpan::Idle;
                self.span_tokens.clear();
                self.emitted_bytes = 0;
            }
            TOK_END_SAMPLING | TOK_MSG_SYSTEM | TOK_MSG_USER | TOK_MSG_TOOL => {
                self.flush_text_span(tokenizer, &mut out);
                self.span = StreamSpan::Idle;
                self.span_tokens.clear();
                self.emitted_bytes = 0;
            }
            _ => {
                match self.span {
                    StreamSpan::Thinking | StreamSpan::Content => {
                        if matches!(tokenizer.inner.get_decoder(),
                            Some(tokenizers::decoders::DecoderWrapper::ByteLevel(_))) {
                            let piece = tokenizer.inner.id_to_token(tok);
                            if let Some(delta) = piece.and_then(|s| self.byte_stream.push(&s)) {
                                out.push(if self.span == StreamSpan::Thinking {
                                    ParsedDelta::Reasoning(delta)
                                } else {
                                    ParsedDelta::Content(delta)
                                });
                            }
                        } else {
                            self.span_tokens.push(tok);
                            self.flush_text_span(tokenizer, &mut out);
                        }
                    }
                    StreamSpan::ToolJson => self.span_tokens.push(tok),
                    StreamSpan::Idle | StreamSpan::ToolHeader => {}
                }
                return out;
            }
        }
        self.byte_stream.bytes.clear();
        self.byte_stream.text.clear();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_prompt_formatting() {
        let p = format_chat_prompt(Some("Be concise."), "Hello", 0.0);
        assert!(p.starts_with("<|message_system|><|content_text|>Be concise.<|end_message|>"));
        assert!(p.contains("Thinking effort level: 0<|end_message|>"));
        assert!(p.ends_with("<|message_user|><|content_text|>Hello<|end_message|><|message_model|><|content_text|>"));
        assert!(format_chat_prompt(None, "Hello", 0.2).ends_with("<|message_model|>"));
    }

    #[test]
    fn history_renderer_ends_before_user_or_grouped_tool_results() {
        let messages = vec![
            serde_json::json!({"role":"user","content":"Start."}),
            serde_json::json!({"role":"assistant","content":"Working."}),
            serde_json::json!({"role":"tool","content":"First result"}),
            serde_json::json!({"role":"tool","content":"Second result"}),
            serde_json::json!({"role":"system","content":"Reminder."}),
        ];
        let history = history_before_last_input(&messages).unwrap();
        assert_eq!(history, &messages[..2]);
        let prefix = render_chat_history(history, None, None, 0.0).unwrap();
        let full = render_chat_prompt(&messages, None, None, 0.0).unwrap();
        assert!(full.strip_prefix(&prefix).unwrap().starts_with("<|message_tool|>"));
        assert_eq!(strict_token_prefix(&[1,2,3], &[1,2]), Some(2));
        assert_eq!(strict_token_prefix(&[1,2], &[1,2]), None);
        assert_eq!(strict_token_prefix(&[1,2,3], &[1,3]), None);
    }

    #[test]
    fn render_chat_prompt_with_effort_and_tools() {
        assert_eq!(parse_reasoning_effort(None).unwrap(), 0.9);
        assert_eq!(parse_reasoning_effort(Some(&serde_json::json!("low"))).unwrap(), 0.2);
        assert_eq!(parse_reasoning_effort(Some(&serde_json::json!("none"))).unwrap(), 0.0);

        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
        })];
        let msgs = vec![
            serde_json::json!({"role": "user", "content": "Weather in Paris?"}),
            serde_json::json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}
                }]
            }),
            serde_json::json!({"role": "tool", "tool_call_id": "call_1", "content": "20C"}),
        ];
        let rendered = render_chat_prompt(&msgs, Some(&tools), None, 0.2).unwrap();
        assert!(rendered.starts_with("<|message_system|>tool_declare<|content_xml|>"));
        assert!(rendered.contains("Thinking effort level: 0.2<|end_message|>"));
        assert!(rendered.contains("<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>"));
        assert!(rendered.contains("<|message_tool|>get_weather<|content_text|>20C<|end_message|>"));
        assert!(rendered.ends_with("<|message_model|>"));
    }

    #[test]
    fn render_effort_none_prefills_only_without_declared_tools() {
        let msgs = [serde_json::json!({"role":"user", "content":"Hello"})];
        for tools in [None, Some(&[][..])] {
            let prompt = render_chat_prompt(&msgs, tools, None, 0.0).unwrap();
            assert!(prompt.ends_with("<|message_model|><|content_text|>"));
        }
        let tools = [serde_json::json!({"type":"function","function":{"name":"weather"}})];
        assert!(render_chat_prompt(&msgs, Some(&tools), None, 0.0)
            .unwrap().ends_with("<|message_model|>"));
        assert!(render_chat_prompt(&msgs, None, None, 0.2)
            .unwrap().ends_with("<|message_model|>"));
    }

    #[test]
    fn byte_level_stream_does_not_retain_emitted_tokens() {
        let vocab = [("a".into(), 0), ("â".into(), 1), ("Ĥ".into(), 2), ("¬".into(), 3),
                     ("ÿ".into(), 4)].into_iter().collect();
        let model = tokenizers::models::wordlevel::WordLevel::builder().vocab(vocab).build().unwrap();
        let mut inner = Tokenizer::new(model);
        inner.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
        let tok = BareTokenizer { inner };
        let mut parser = InklingStreamParser::new(false);
        for _ in 0..1024 {
            assert_eq!(parser.push_token(0, &tok), [ParsedDelta::Content("a".into())]);
        }
        assert!(parser.span_tokens.is_empty(), "already-emitted text was retained");
        // E2 82 AC spans three token IDs. FF is invalid; like the full decoder,
        // hold its replacement character until the following printable token.
        for id in [1, 2] {
            assert!(parser.push_token(id, &tok).is_empty());
        }
        assert_eq!(parser.push_token(3, &tok), [ParsedDelta::Content("€".into())]);
        assert!(parser.push_token(4, &tok).is_empty());
        assert_eq!(parser.push_token(0, &tok), [ParsedDelta::Content("�a".into())]);
        parser.push_token(1, &tok);
        parser.push_token(TOK_CONTENT_THINKING, &tok);
        assert_eq!(parser.push_token(0, &tok), [ParsedDelta::Reasoning("a".into())]);
    }

    #[test]
    fn byte_level_deltas_match_full_prefix_decoding() {
        let pieces = ["â", "Ĥ", "¬", "Ġ雪", "�", "aâ", "ÿ"];
        let vocab = pieces.into_iter().enumerate().map(|(i, s)| (s.to_owned(), i as u32)).collect();
        let model = tokenizers::models::wordlevel::WordLevel::builder().vocab(vocab).build().unwrap();
        let mut inner = Tokenizer::new(model);
        inner.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
        inner.add_special_tokens(&[tokenizers::AddedToken::from("<extra>", true)]);
        let extra = inner.token_to_id("<extra>").unwrap();
        let tok = BareTokenizer { inner };
        let mut parser = InklingStreamParser::new(false);
        for marker in [TOK_CONTENT_TEXT, TOK_CONTENT_THINKING, TOK_CONTENT_TEXT] {
            assert!(parser.push_token(marker, &tok).is_empty());
            let mut ids = Vec::new();
            let mut emitted = String::new();
            for id in [0, 999, 1, 2, 3, 4, extra, 5, 6, 3, 5] {
                ids.push(id);
                let full = tok.decode(&ids, false).unwrap();
                let mut expected = Vec::new();
                if !full.ends_with('\u{FFFD}') && full != emitted {
                    let delta = full.strip_prefix(&emitted).unwrap().to_owned();
                    expected.push(if marker == TOK_CONTENT_TEXT {
                        ParsedDelta::Content(delta)
                    } else {
                        ParsedDelta::Reasoning(delta)
                    });
                    emitted = full;
                }
                assert_eq!(parser.push_token(id, &tok), expected);
            }
        }
        for marker in [TOK_MSG_MODEL, TOK_CONTENT_TOOL_JSON, TOK_END_MESSAGE, TOK_END_SAMPLING] {
            assert!(parser.push_token(marker, &tok).is_empty());
        }
    }

    /// Run on each revision with the same BARE_MODEL_DIR to isolate CPU stream
    /// parsing from model execution, networking, and checkpoint load.
    #[test]
    #[ignore]
    fn bench_inkling_stream_parser() {
        let tok = BareTokenizer::from_dir(std::env::var("BARE_MODEL_DIR").unwrap()).unwrap();
        let text = "fn sum(xs: &[usize]) -> usize { xs.iter().sum() } // € 日本語\n";
        let input = tok.encode(text, false).unwrap();
        for n in [256, 1024, 4096] {
            let ids: Vec<_> = input.iter().copied().cycle().take(n).collect();
            let expected = (0..=ids.len()).rev().map(|end| tok.decode(&ids[..end], false).unwrap())
                .find(|s| !s.ends_with('\u{FFFD}')).unwrap();
            let mut parser = InklingStreamParser::new(false);
            let mut emitted = String::new();
            let start = std::time::Instant::now();
            for id in ids {
                for event in parser.push_token(id, &tok) {
                    if let ParsedDelta::Content(delta) = event {
                        emitted.push_str(&delta);
                    }
                }
            }
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(emitted, expected);
            println!("{n} tokens: {ms:.3} ms");
        }
    }

    #[test]
    fn tool_call_ids_differ_across_turns() {
        let call = r#"{"name":"lookup","args":{}}"#;
        let vocab = [(call.into(), 0)].into_iter().collect();
        let model = tokenizers::models::wordlevel::WordLevel::builder().vocab(vocab).build().unwrap();
        let tok = BareTokenizer { inner: Tokenizer::new(model) };
        let mut ids = std::collections::HashSet::new();
        for _ in 0..3 {
            let mut parser = InklingStreamParser::new(true);
            for expected in 0..2 {
                parser.push_token(TOK_CONTENT_TOOL_JSON, &tok);
                parser.push_token(0, &tok);
                let events = parser.push_token(TOK_END_MESSAGE, &tok);
                let [ParsedDelta::ToolCall { index, id, .. }] = &events[..] else {
                    panic!("{events:?}");
                };
                assert_eq!(*index, expected);
                assert!(id.starts_with("call_bare_"), "{id}");
                assert!(ids.insert(id.clone()), "repeated {id}");
            }
        }
    }

    #[test]
    fn prefilled_content_stream_emits_first_sampled_token() {
        let vocab = [("Paris".into(), 0)].into_iter().collect();
        let model = tokenizers::models::wordlevel::WordLevel::builder().vocab(vocab).build().unwrap();
        let tok = BareTokenizer { inner: Tokenizer::new(model) };
        let mut parser = InklingStreamParser::for_prompt(true, &[TOK_MSG_MODEL, TOK_CONTENT_TEXT]);
        assert_eq!(parser.push_token(0, &tok), vec![ParsedDelta::Content("Paris".into())]);
        assert!(InklingStreamParser::for_prompt(true, &[TOK_MSG_MODEL]).push_token(0, &tok).is_empty());
    }

    #[test]
    fn stream_parser_extracts_reasoning_content_and_tool_calls() {
        let model_tok = std::path::Path::new("/home/decapostos/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6/tokenizer.json");
        if !model_tok.exists() {
            return;
        }
        let tok = BareTokenizer::from_dir(model_tok.parent().unwrap()).unwrap();
        let mut parser = InklingStreamParser::new(true);

        let mut events = Vec::new();
        let mut feed = |ids: &[u32]| {
            for &id in ids {
                events.extend(parser.push_token(id, &tok));
            }
        };

        feed(&[TOK_CONTENT_THINKING]);
        feed(&tok.encode("Plan", false).unwrap());
        feed(&[TOK_END_MESSAGE, TOK_CONTENT_TEXT]);
        feed(&tok.encode("Paris", false).unwrap());
        feed(&[TOK_END_MESSAGE, TOK_MSG_MODEL]);
        feed(&tok.encode("get_weather", false).unwrap());
        feed(&[TOK_CONTENT_TOOL_JSON]);
        feed(&tok.encode("{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}", false).unwrap());
        feed(&[TOK_END_MESSAGE, TOK_END_SAMPLING]);

        assert!(events.iter().any(|e| matches!(e, ParsedDelta::Reasoning(s) if s == "Plan")));
        assert!(events.iter().any(|e| matches!(e, ParsedDelta::Content(s) if s == "Paris")));
        assert!(events.iter().any(|e| matches!(e, ParsedDelta::ToolCall { name, arguments, .. } if name == "get_weather" && arguments.contains("Paris"))));
        assert!(parser.saw_tool_call);
    }
}
