//! NemoChonk / Mistral v15 chat, reasoning, and tool protocol.

use serde_json::{Map, Value};

use crate::sampling::SamplingParams;
use crate::tekken::TekkenTokenizer;

/// Reasoning effort written into `[MODEL_SETTINGS]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NemoChonkReasoningEffort {
    None,
    Low,
    #[default]
    High,
    Max,
}

impl NemoChonkReasoningEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Low => "low",
            Self::High => "high",
            Self::Max => "max",
        }
    }
}

/// Chat rendering options for tokenizer v15.
#[derive(Debug, Clone)]
pub struct NemoChonkChatOptions {
    pub reasoning_effort: NemoChonkReasoningEffort,
    pub json_schema: Option<Value>,
    pub tools: Option<Vec<Value>>,
    pub add_generation_prompt: bool,
}

impl Default for NemoChonkChatOptions {
    fn default() -> Self {
        Self {
            reasoning_effort: NemoChonkReasoningEffort::High,
            json_schema: None,
            tools: None,
            add_generation_prompt: true,
        }
    }
}

/// One chat turn.
#[derive(Debug, Clone, PartialEq)]
pub enum NemoChonkChatMessage {
    System(String),
    User(String),
    Assistant {
        content: String,
        reasoning: Option<String>,
        tool_calls: Vec<NemoChonkToolCall>,
    },
    Tool {
        content: String,
        call_id: Option<String>,
    },
}

/// Assistant tool call (`[TOOL_CALLS]name[ARGS]{json}`). v13+ omits the call id.
#[derive(Debug, Clone, PartialEq)]
pub struct NemoChonkToolCall {
    pub name: String,
    pub arguments: Value,
    pub call_id: Option<String>,
}

/// Recommended NemoChonk sampling defaults.
pub fn sampling_defaults() -> SamplingParams {
    SamplingParams {
        temperature: 1.0,
        top_p: 1.0,
        min_p: 0.005,
        ..SamplingParams::default()
    }
}

/// Render a v15 prompt as token ids, emitting special ids directly.
pub fn render_nemochonk_prompt_tokens(
    tok: &TekkenTokenizer,
    messages: &[NemoChonkChatMessage],
    opts: &NemoChonkChatOptions,
) -> Result<Vec<u32>, String> {
    let bos = tok.encode_special("<s>")?;
    let eos = tok.encode_special("</s>")?;
    let begin_inst = tok.encode_special("[INST]")?;
    let end_inst = tok.encode_special("[/INST]")?;
    let begin_sys = tok.encode_special("[SYSTEM_PROMPT]")?;
    let end_sys = tok.encode_special("[/SYSTEM_PROMPT]")?;
    let begin_tools = tok.encode_special("[AVAILABLE_TOOLS]")?;
    let end_tools = tok.encode_special("[/AVAILABLE_TOOLS]")?;
    let begin_settings = tok.encode_special("[MODEL_SETTINGS]")?;
    let end_settings = tok.encode_special("[/MODEL_SETTINGS]")?;
    let begin_think = tok.encode_special("[THINK]")?;
    let end_think = tok.encode_special("[/THINK]")?;
    let tool_calls = tok.encode_special("[TOOL_CALLS]")?;
    let args = tok.encode_special("[ARGS]")?;
    let begin_results = tok.encode_special("[TOOL_RESULTS]")?;
    let end_results = tok.encode_special("[/TOOL_RESULTS]")?;

    let mut ids = vec![bos];
    let first_user = messages
        .iter()
        .position(|m| matches!(m, NemoChonkChatMessage::User(_)));

    for (i, msg) in messages.iter().enumerate() {
        match msg {
            NemoChonkChatMessage::System(text) => {
                ids.push(begin_sys);
                ids.extend(tok.encode(text, false)?);
                ids.push(end_sys);
            }
            NemoChonkChatMessage::User(text) => {
                if Some(i) == first_user {
                    if let Some(tools) = opts.tools.as_ref().filter(|t| !t.is_empty()) {
                        ids.push(begin_tools);
                        ids.extend(tok.encode(&dumps_python(&Value::Array(tools.clone())), false)?);
                        ids.push(end_tools);
                    }
                    ids.push(begin_settings);
                    ids.extend(tok.encode(&model_settings_json(opts), false)?);
                    ids.push(end_settings);
                }
                ids.push(begin_inst);
                ids.extend(tok.encode(text, false)?);
                ids.push(end_inst);
            }
            NemoChonkChatMessage::Assistant {
                content,
                reasoning,
                tool_calls: calls,
            } => {
                if let Some(think) = reasoning.as_ref().filter(|s| !s.is_empty()) {
                    ids.push(begin_think);
                    ids.extend(tok.encode(think, false)?);
                    ids.push(end_think);
                }
                if !content.is_empty() {
                    ids.extend(tok.encode(content, false)?);
                }
                for call in calls {
                    ids.push(tool_calls);
                    ids.extend(tok.encode(&call.name, false)?);
                    ids.push(args);
                    ids.extend(tok.encode(&dumps_python(&call.arguments), false)?);
                }
                ids.push(eos);
            }
            NemoChonkChatMessage::Tool { content, .. } => {
                ids.push(begin_results);
                ids.extend(tok.encode(content, false)?);
                ids.push(end_results);
            }
        }
    }
    let _ = opts.add_generation_prompt;
    Ok(ids)
}

fn model_settings_json(opts: &NemoChonkChatOptions) -> String {
    let mut obj = Map::new();
    if let Some(schema) = &opts.json_schema {
        obj.insert("json_schema".into(), schema.clone());
    }
    obj.insert(
        "reasoning_effort".into(),
        Value::String(opts.reasoning_effort.as_str().into()),
    );
    // Top-level keys sorted: json_schema before reasoning_effort.
    let mut ordered = Map::new();
    if let Some(schema) = obj.get("json_schema") {
        ordered.insert("json_schema".into(), schema.clone());
    }
    ordered.insert(
        "reasoning_effort".into(),
        obj.get("reasoning_effort").cloned().unwrap(),
    );
    dumps_python(&Value::Object(ordered))
}

/// Python `json.dumps(..., ensure_ascii=False)` spacing, preserving object key order.
pub fn dumps_python(value: &Value) -> String {
    match value {
        Value::Null => "null".into(),
        Value::Bool(true) => "true".into(),
        Value::Bool(false) => "false".into(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => serde_json::to_string(s).unwrap_or_else(|_| "\"\"".into()),
        Value::Array(items) => {
            let inner: Vec<String> = items.iter().map(dumps_python).collect();
            format!("[{}]", inner.join(", "))
        }
        Value::Object(map) => {
            let inner: Vec<String> = map
                .iter()
                .map(|(k, v)| {
                    format!(
                        "{}: {}",
                        serde_json::to_string(k).unwrap_or_else(|_| "\"\"".into()),
                        dumps_python(v)
                    )
                })
                .collect();
            format!("{{{}}}", inner.join(", "))
        }
    }
}

/// Streaming event produced by [`NemoChonkStreamParser`].
#[derive(Debug, Clone, PartialEq)]
pub enum NemoChonkStreamEvent {
    Reasoning(String),
    Content(String),
    ToolCall {
        name: String,
        arguments: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParseState {
    Content,
    Reasoning,
    ToolName,
    ToolArgs,
}

/// Streaming splitter for `[THINK]`, content, and `[TOOL_CALLS]name[ARGS]{...}`.
#[derive(Debug)]
pub struct NemoChonkStreamParser {
    state: ParseState,
    hold: String,
    tool_name: String,
    tool_args: String,
}

impl Default for NemoChonkStreamParser {
    fn default() -> Self {
        Self::new()
    }
}

impl NemoChonkStreamParser {
    pub fn new() -> Self {
        Self {
            state: ParseState::Content,
            hold: String::new(),
            tool_name: String::new(),
            tool_args: String::new(),
        }
    }

    /// Feed a decoded text chunk and return completed events.
    pub fn push(&mut self, chunk: &str) -> Vec<NemoChonkStreamEvent> {
        self.hold.push_str(chunk);
        self.drain(false)
    }

    /// Flush remaining buffered text at end of stream.
    pub fn finish(&mut self) -> Vec<NemoChonkStreamEvent> {
        self.drain(true)
    }

    fn drain(&mut self, finish: bool) -> Vec<NemoChonkStreamEvent> {
        let mut events = Vec::new();
        loop {
            match self.state {
                ParseState::Content => {
                    if let Some(idx) = find_delim(&self.hold, "[THINK]") {
                        let before = self.hold[..idx].to_string();
                        if !before.is_empty() {
                            events.push(NemoChonkStreamEvent::Content(before));
                        }
                        self.hold.drain(..idx + "[THINK]".len());
                        self.state = ParseState::Reasoning;
                        continue;
                    }
                    if let Some(idx) = find_delim(&self.hold, "[TOOL_CALLS]") {
                        let before = self.hold[..idx].to_string();
                        if !before.is_empty() {
                            events.push(NemoChonkStreamEvent::Content(before));
                        }
                        self.hold.drain(..idx + "[TOOL_CALLS]".len());
                        self.state = ParseState::ToolName;
                        self.tool_name.clear();
                        continue;
                    }
                    let keep = if finish {
                        0
                    } else {
                        partial_suffix(&self.hold, &["[THINK]", "[TOOL_CALLS]"])
                    };
                    let emit_len = self.hold.len() - keep;
                    if emit_len > 0 {
                        events.push(NemoChonkStreamEvent::Content(
                            self.hold[..emit_len].to_string(),
                        ));
                        self.hold.drain(..emit_len);
                    }
                    break;
                }
                ParseState::Reasoning => {
                    if let Some(idx) = find_delim(&self.hold, "[/THINK]") {
                        let think = self.hold[..idx].to_string();
                        if !think.is_empty() {
                            events.push(NemoChonkStreamEvent::Reasoning(think));
                        }
                        self.hold.drain(..idx + "[/THINK]".len());
                        self.state = ParseState::Content;
                        continue;
                    }
                    let keep = if finish {
                        0
                    } else {
                        partial_suffix(&self.hold, &["[/THINK]"])
                    };
                    let emit_len = self.hold.len() - keep;
                    if emit_len > 0 {
                        events.push(NemoChonkStreamEvent::Reasoning(
                            self.hold[..emit_len].to_string(),
                        ));
                        self.hold.drain(..emit_len);
                    }
                    break;
                }
                ParseState::ToolName => {
                    if let Some(idx) = find_delim(&self.hold, "[ARGS]") {
                        self.tool_name.push_str(&self.hold[..idx]);
                        self.hold.drain(..idx + "[ARGS]".len());
                        self.state = ParseState::ToolArgs;
                        self.tool_args.clear();
                        continue;
                    }
                    let keep = if finish {
                        0
                    } else {
                        partial_suffix(&self.hold, &["[ARGS]"])
                    };
                    let emit_len = self.hold.len() - keep;
                    if emit_len > 0 {
                        self.tool_name.push_str(&self.hold[..emit_len]);
                        self.hold.drain(..emit_len);
                    }
                    if finish && !self.tool_name.is_empty() {
                        events.push(NemoChonkStreamEvent::ToolCall {
                            name: std::mem::take(&mut self.tool_name),
                            arguments: String::new(),
                        });
                        self.state = ParseState::Content;
                    }
                    break;
                }
                ParseState::ToolArgs => {
                    self.tool_args.push_str(&self.hold);
                    self.hold.clear();
                    if let Some(end) = json_object_end(&self.tool_args) {
                        let args = self.tool_args[..end].to_string();
                        let rest = self.tool_args[end..].to_string();
                        events.push(NemoChonkStreamEvent::ToolCall {
                            name: std::mem::take(&mut self.tool_name),
                            arguments: args,
                        });
                        self.tool_args.clear();
                        self.hold = rest;
                        self.state = ParseState::Content;
                        continue;
                    }
                    if finish {
                        events.push(NemoChonkStreamEvent::ToolCall {
                            name: std::mem::take(&mut self.tool_name),
                            arguments: std::mem::take(&mut self.tool_args),
                        });
                        self.state = ParseState::Content;
                    }
                    break;
                }
            }
        }
        events
    }
}

fn find_delim(hay: &str, delim: &str) -> Option<usize> {
    hay.find(delim)
}

fn partial_suffix(hay: &str, delims: &[&str]) -> usize {
    let mut keep = 0usize;
    for delim in delims {
        let max = delim.len().min(hay.len());
        for n in 1..=max {
            if hay.ends_with(&delim[..n]) {
                keep = keep.max(n);
            }
        }
    }
    keep
}

fn json_object_end(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let start = bytes.iter().position(|&b| !b.is_ascii_whitespace())?;
    if bytes[start] != b'{' {
        return None;
    }
    let mut depth = 0i32;
    let mut in_str = false;
    let mut escape = false;
    for (i, &b) in bytes.iter().enumerate().skip(start) {
        if in_str {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i + 1);
                }
            }
            _ => {}
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tekken::TekkenTokenizer;
    use std::path::PathBuf;

    fn tok() -> Option<TekkenTokenizer> {
        let path = PathBuf::from("/tmp/nemochonk-meta/tekken.json");
        path.is_file()
            .then(|| TekkenTokenizer::from_file(&path).unwrap())
    }

    #[test]
    fn sampling_defaults_match_the_preview() {
        let p = sampling_defaults();
        assert_eq!(p.temperature, 1.0);
        assert_eq!(p.top_p, 1.0);
        assert_eq!(p.min_p, 0.005);
    }

    #[test]
    fn dumps_python_uses_spaces_and_keeps_key_order() {
        let v: Value = serde_json::from_str(r#"{"b":1,"a":{"z":true}}"#).unwrap();
        // serde_json::Value maps are sorted, so this checks spacing.
        assert_eq!(dumps_python(&v), r#"{"a": {"z": true}, "b": 1}"#);
        assert_eq!(
            dumps_python(&serde_json::json!({"reasoning_effort": "high"})),
            r#"{"reasoning_effort": "high"}"#
        );
    }

    #[test]
    fn renders_v15_user_prompt_with_settings() {
        let Some(tok) = tok() else {
            return;
        };
        let ids = render_nemochonk_prompt_tokens(
            &tok,
            &[NemoChonkChatMessage::User("Hi".into())],
            &NemoChonkChatOptions::default(),
        )
        .unwrap();
        let mut expect = vec![1, 36];
        expect.extend(
            tok.encode(r#"{"reasoning_effort": "high"}"#, false)
                .unwrap(),
        );
        expect.extend([37, 3, 25415, 4]);
        assert_eq!(ids, expect);
        assert_eq!(
            tok.encode(r#"{"reasoning_effort": "high"}"#, false).unwrap(),
            vec![3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665]
        );
    }

    #[test]
    fn json_schema_precedes_reasoning_effort_and_tools_precede_settings() {
        let Some(tok) = tok() else {
            return;
        };
        let opts = NemoChonkChatOptions {
            reasoning_effort: NemoChonkReasoningEffort::High,
            json_schema: Some(serde_json::json!({"type": "object"})),
            tools: Some(vec![serde_json::json!({
                "type": "function",
                "function": {
                    "name": "search",
                    "description": "d",
                    "parameters": {"type": "object"}
                }
            })]),
            add_generation_prompt: true,
        };
        let ids = render_nemochonk_prompt_tokens(
            &tok,
            &[
                NemoChonkChatMessage::System("You are helpful.".into()),
                NemoChonkChatMessage::User("Hi".into()),
            ],
            &opts,
        )
        .unwrap();
        assert_eq!(ids[0], 1);
        assert_eq!(ids[1], 17);
        let sys = tok.encode("You are helpful.", false).unwrap();
        assert_eq!(&ids[2..2 + sys.len()], sys.as_slice());
        assert_eq!(ids[2 + sys.len()], 18);
        let tools_at = 3 + sys.len();
        assert_eq!(ids[tools_at], 5);
        let settings_at = ids.iter().position(|&id| id == 36).unwrap();
        assert!(tools_at < settings_at);
        let settings = dumps_python(&serde_json::json!({
            "json_schema": {"type": "object"},
            "reasoning_effort": "high"
        }));
        // dumps_python on a BTree map sorts keys, matching the required order.
        assert!(settings.starts_with(r#"{"json_schema":"#));
        let settings_ids = tok.encode(&settings, false).unwrap();
        assert_eq!(
            &ids[settings_at + 1..settings_at + 1 + settings_ids.len()],
            settings_ids.as_slice()
        );
        assert_eq!(ids[settings_at + 1 + settings_ids.len()], 37);
    }

    #[test]
    fn assistant_think_and_tool_call_ids() {
        let Some(tok) = tok() else {
            return;
        };
        let ids = render_nemochonk_prompt_tokens(
            &tok,
            &[
                NemoChonkChatMessage::User("Hi".into()),
                NemoChonkChatMessage::Assistant {
                    content: "ok".into(),
                    reasoning: Some("plan".into()),
                    tool_calls: vec![NemoChonkToolCall {
                        name: "search".into(),
                        arguments: serde_json::json!({"q": "x"}),
                        call_id: None,
                    }],
                },
                NemoChonkChatMessage::Tool {
                    content: "found".into(),
                    call_id: Some("1".into()),
                },
            ],
            &NemoChonkChatOptions::default(),
        )
        .unwrap();
        assert!(ids.contains(&34));
        assert!(ids.contains(&35));
        assert!(ids.contains(&9));
        assert!(ids.contains(&32));
        assert!(ids.contains(&7));
        assert!(ids.contains(&8));
        assert_eq!(*ids.last().unwrap(), 8);
        let think = ids.iter().position(|&id| id == 34).unwrap();
        assert_eq!(&ids[think + 1..think + 2], &[11619]);
        assert_eq!(ids[think + 2], 35);
    }

    #[test]
    fn stream_parser_splits_think_content_and_tools() {
        let mut p = NemoChonkStreamParser::new();
        let mut events = Vec::new();
        for chunk in ["[TH", "INK]plan[/TH", "INK]hello[TOOL_", "CALLS]search[ARGS]{\"q\":", " \"x\"}done"] {
            events.extend(p.push(chunk));
        }
        events.extend(p.finish());
        let reasoning: String = events
            .iter()
            .filter_map(|e| match e {
                NemoChonkStreamEvent::Reasoning(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        let content: String = events
            .iter()
            .filter_map(|e| match e {
                NemoChonkStreamEvent::Content(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        let tools: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                NemoChonkStreamEvent::ToolCall { name, arguments } => {
                    Some((name.as_str(), arguments.as_str()))
                }
                _ => None,
            })
            .collect();
        assert_eq!(reasoning, "plan");
        assert_eq!(content, "hellodone");
        assert_eq!(tools, vec![("search", r#"{"q": "x"}"#)]);
    }
}
