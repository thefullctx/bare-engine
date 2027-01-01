//! NemoChonk / Mistral v15 chat, reasoning, and tool protocol.

use serde::Deserialize;
use serde_json::Value;

use crate::qwen4_protocol::ChatValue;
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
    /// In the key order of the request, which decides the token ids.
    pub tools: Option<Vec<ChatValue>>,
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
#[derive(Debug, Clone)]
pub struct NemoChonkToolCall {
    pub name: String,
    /// In the key order of the request, so that a call the model made renders to its own tokens.
    pub arguments: ChatValue,
    pub call_id: Option<String>,
}

/// Equal calls render the same, so the order of the argument keys counts.
impl PartialEq for NemoChonkToolCall {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.call_id == other.call_id
            && dumps_python(&self.arguments) == dumps_python(&other.arguments)
    }
}

/// `value` with its object keys in the order it has them, which for a [`Value`] is sorted.
/// Parse JSON text as a [`ChatValue`] directly to keep the order of the text.
pub fn chat_value(value: &Value) -> Result<ChatValue, String> {
    ChatValue::deserialize(value).map_err(|e| e.to_string())
}

/// The member `key` of an object.
pub fn chat_field<'a>(value: &'a ChatValue, key: &str) -> Option<&'a ChatValue> {
    match value {
        ChatValue::Object(fields) => fields.iter().find(|(name, _)| name == key).map(|(_, v)| v),
        _ => None,
    }
}

pub fn chat_str(value: &ChatValue) -> Option<&str> {
    match value {
        ChatValue::String(text) => Some(text),
        _ => None,
    }
}

pub fn chat_list(value: &ChatValue) -> Option<&[ChatValue]> {
    match value {
        ChatValue::Array(items) => Some(items),
        _ => None,
    }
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
    Ok(render_nemochonk_prompt_tokens_with_system_prefix_len(tok, messages, opts)?.0)
}

/// [`render_nemochonk_prompt_tokens`] plus the length of the leading system+tools prefix.
///
/// The prefix covers BOS, every leading system message, and tool definitions rendered
/// before the first user turn. It is `0` when the conversation has neither leading
/// system messages nor tools. Conversations that share that leading text and the same
/// tools produce identical `tokens[..leading_system_prefix_tokens]`.
pub fn render_nemochonk_prompt_tokens_with_system_prefix_len(
    tok: &TekkenTokenizer,
    messages: &[NemoChonkChatMessage],
    opts: &NemoChonkChatOptions,
) -> Result<(Vec<u32>, usize), String> {
    render_nemochonk_prompt_tokens_reusing_system_prefix(tok, messages, opts, None)
}

/// Same as [`render_nemochonk_prompt_tokens_with_system_prefix_len`], but reuse
/// `cached_prefix` for the leading system+tools tokens when it is supplied.
pub fn render_nemochonk_prompt_tokens_reusing_system_prefix(
    tok: &TekkenTokenizer,
    messages: &[NemoChonkChatMessage],
    opts: &NemoChonkChatOptions,
    cached_prefix: Option<&[u32]>,
) -> Result<(Vec<u32>, usize), String> {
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

    let first_user = messages
        .iter()
        .position(|m| matches!(m, NemoChonkChatMessage::User(_)));
    let leading_systems = messages
        .iter()
        .take_while(|m| matches!(m, NemoChonkChatMessage::System(_)))
        .count();
    let has_tools = opts.tools.as_ref().is_some_and(|t| !t.is_empty()) && first_user.is_some();
    let has_prefix = leading_systems > 0 || has_tools;
    let reuse = cached_prefix.filter(|prefix| has_prefix && !prefix.is_empty());

    let mut ids = match reuse {
        Some(prefix) => prefix.to_vec(),
        None => vec![bos],
    };
    let mut prefix_len = reuse.map_or(0, <[u32]>::len);
    let mut leading_open = true;

    for (i, msg) in messages.iter().enumerate() {
        match msg {
            NemoChonkChatMessage::System(text) => {
                if leading_open && reuse.is_some() {
                    continue;
                }
                ids.push(begin_sys);
                ids.extend(tok.encode(text, false)?);
                ids.push(end_sys);
                if leading_open {
                    prefix_len = ids.len();
                }
            }
            NemoChonkChatMessage::User(text) => {
                leading_open = false;
                if Some(i) == first_user {
                    if has_tools && reuse.is_none() {
                        let tools = opts.tools.as_ref().expect("has_tools");
                        ids.push(begin_tools);
                        ids.extend(tok.encode(&dumps_list(tools), false)?);
                        ids.push(end_tools);
                        prefix_len = ids.len();
                    }
                    ids.push(begin_settings);
                    ids.extend(tok.encode(&model_settings_json(opts)?, false)?);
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
                leading_open = false;
                if let Some(think) = reasoning.as_ref().filter(|s| !s.is_empty()) {
                    ids.push(begin_think);
                    ids.extend(tok.encode(think, false)?);
                    ids.push(end_think);
                } else if opts.reasoning_effort == NemoChonkReasoningEffort::None {
                    // Match Turn 1's generation prefill so a stripped follow-up reuses the prefix.
                    ids.push(begin_think);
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
                leading_open = false;
                ids.push(begin_results);
                ids.extend(tok.encode(content, false)?);
                ids.push(end_results);
            }
        }
    }
    if !has_prefix {
        prefix_len = 0;
    } else if reuse.is_none() && prefix_len == 0 {
        prefix_len = ids.len();
    }
    if opts.add_generation_prompt
        && opts.reasoning_effort == NemoChonkReasoningEffort::None
        && !messages.is_empty()
        && !matches!(
            messages.last(),
            Some(NemoChonkChatMessage::Assistant { .. })
        )
    {
        ids.push(begin_think);
        ids.push(end_think);
    }
    Ok((ids, prefix_len))
}

fn model_settings_json(opts: &NemoChonkChatOptions) -> Result<String, String> {
    // Top-level keys sorted: json_schema before reasoning_effort.
    let mut fields = Vec::new();
    if let Some(schema) = &opts.json_schema {
        fields.push(("json_schema".to_owned(), chat_value(schema)?));
    }
    let effort = ChatValue::String(opts.reasoning_effort.as_str().into());
    fields.push(("reasoning_effort".to_owned(), effort));
    Ok(dumps_python(&ChatValue::Object(fields)))
}

fn quoted(text: &str) -> String {
    serde_json::to_string(text).unwrap_or_else(|_| "\"\"".into())
}

fn dumps_list(items: &[ChatValue]) -> String {
    let inner: Vec<String> = items.iter().map(dumps_python).collect();
    format!("[{}]", inner.join(", "))
}

/// Python `json.dumps(..., ensure_ascii=False)` spacing, preserving object key order.
pub fn dumps_python(value: &ChatValue) -> String {
    match value {
        ChatValue::Null => "null".into(),
        ChatValue::Bool(true) => "true".into(),
        ChatValue::Bool(false) => "false".into(),
        ChatValue::Number(n) => n.to_string(),
        ChatValue::String(s) => quoted(s),
        ChatValue::Array(items) => dumps_list(items),
        ChatValue::Object(fields) => {
            let inner: Vec<String> = fields
                .iter()
                .map(|(k, v)| format!("{}: {}", quoted(k), dumps_python(v)))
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
    ToolCall { name: String, arguments: String },
}

/// The special tokens that structure an answer. Only the token itself counts: its spelling in
/// ordinary text is text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemoChonkControl {
    Think,
    EndThink,
    ToolCalls,
    Args,
}

impl NemoChonkControl {
    /// The control token that `id` is, if any.
    pub fn from_token(tok: &TekkenTokenizer, id: u32) -> Option<Self> {
        if !tok.is_special_id(id) {
            return None;
        }
        let name = tok.id_to_token(id).ok()?;
        [Self::Think, Self::EndThink, Self::ToolCalls, Self::Args]
            .into_iter()
            .find(|control| control.as_str() == name)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Think => "[THINK]",
            Self::EndThink => "[/THINK]",
            Self::ToolCalls => "[TOOL_CALLS]",
            Self::Args => "[ARGS]",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum ParseState {
    #[default]
    Content,
    Reasoning,
    ToolName,
    ToolArgs,
}

/// Streaming splitter for `[THINK]`, content, and `[TOOL_CALLS]name[ARGS]{...}`. Text goes to
/// [`Self::push`], and the control tokens between it to [`Self::control`].
#[derive(Debug, Default)]
pub struct NemoChonkStreamParser {
    state: ParseState,
    tool_name: String,
    tool_args: String,
}

impl NemoChonkStreamParser {
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether the text that comes next is reasoning.
    pub fn in_reasoning(&self) -> bool {
        self.state == ParseState::Reasoning
    }

    /// Takes a control token. One that has no meaning where it stands is dropped, and so is a
    /// tool call that a new one cuts off.
    pub fn control(&mut self, control: NemoChonkControl) {
        use NemoChonkControl::{Args, EndThink, Think, ToolCalls};
        self.state = match (self.state, control) {
            (ParseState::Content, Think) => ParseState::Reasoning,
            (ParseState::Reasoning, EndThink) => ParseState::Content,
            (ParseState::Content | ParseState::ToolName | ParseState::ToolArgs, ToolCalls) => {
                self.tool_name.clear();
                ParseState::ToolName
            }
            (ParseState::ToolName, Args) => {
                self.tool_args.clear();
                ParseState::ToolArgs
            }
            (state, _) => state,
        };
    }

    /// Feeds decoded text and returns completed events.
    pub fn push(&mut self, text: &str) -> Vec<NemoChonkStreamEvent> {
        if text.is_empty() {
            return Vec::new();
        }
        match self.state {
            ParseState::Content => vec![NemoChonkStreamEvent::Content(text.into())],
            ParseState::Reasoning => vec![NemoChonkStreamEvent::Reasoning(text.into())],
            ParseState::ToolName => {
                self.tool_name.push_str(text);
                Vec::new()
            }
            ParseState::ToolArgs => {
                self.tool_args.push_str(text);
                let Some(end) = json_object_end(&self.tool_args) else {
                    return Vec::new();
                };
                let rest = self.tool_args.split_off(end);
                self.state = ParseState::Content;
                let mut events = vec![NemoChonkStreamEvent::ToolCall {
                    name: std::mem::take(&mut self.tool_name),
                    arguments: std::mem::take(&mut self.tool_args),
                }];
                events.extend(self.push(&rest));
                events
            }
        }
    }

    /// Ends the stream. A tool call without its whole JSON object was cut off and is no call.
    pub fn finish(&mut self) {
        *self = Self::default();
    }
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

    fn chat(json: &str) -> ChatValue {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn dumps_python_uses_spaces_and_keeps_key_order() {
        let v = chat(r#"{"b":1,"a":{"z":true}}"#);
        assert_eq!(dumps_python(&v), r#"{"b": 1, "a": {"z": true}}"#);
        let effort = chat_value(&serde_json::json!({"reasoning_effort": "high"})).unwrap();
        assert_eq!(dumps_python(&effort), r#"{"reasoning_effort": "high"}"#);
        let all = r#"[null, false, -3, 1.5, "é\n", [], {}]"#;
        assert_eq!(dumps_python(&chat(all)), all);
    }

    /// A tool call goes back into the prompt as the tokens the model made it of.
    #[test]
    fn tools_and_calls_render_in_wire_order() {
        let Some(tok) = tok() else {
            return;
        };
        let arguments = r#"{"path": "a.rs", "content": "x", "append": true}"#;
        let tool = r#"{"type": "function", "function": {"name": "write", "description": "d"}}"#;
        let opts = NemoChonkChatOptions {
            tools: Some(vec![chat(tool)]),
            ..NemoChonkChatOptions::default()
        };
        let call = NemoChonkToolCall {
            name: "write".into(),
            arguments: chat(arguments),
            call_id: None,
        };
        let messages = [
            NemoChonkChatMessage::User("Hi".into()),
            NemoChonkChatMessage::Assistant {
                content: String::new(),
                reasoning: None,
                tool_calls: vec![call],
            },
        ];
        let ids = render_nemochonk_prompt_tokens(&tok, &messages, &opts).unwrap();
        let contains = |text: String| {
            let want = tok.encode(&text, false).unwrap();
            ids.windows(want.len()).any(|w| w == want)
        };
        assert!(contains(arguments.into()));
        assert!(contains(format!("[{tool}]")));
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
            tools: Some(vec![chat(
                r#"{"type": "function", "function": {
                    "name": "search", "description": "d", "parameters": {"type": "object"}
                }}"#,
            )]),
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
        let settings = r#"{"json_schema": {"type": "object"}, "reasoning_effort": "high"}"#;
        let settings_ids = tok.encode(settings, false).unwrap();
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
                        arguments: chat(r#"{"q": "x"}"#),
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

    fn none_opts(add_generation_prompt: bool) -> NemoChonkChatOptions {
        NemoChonkChatOptions {
            reasoning_effort: NemoChonkReasoningEffort::None,
            add_generation_prompt,
            ..NemoChonkChatOptions::default()
        }
    }

    fn effort_opts(
        effort: NemoChonkReasoningEffort,
        add_generation_prompt: bool,
    ) -> NemoChonkChatOptions {
        NemoChonkChatOptions {
            reasoning_effort: effort,
            add_generation_prompt,
            ..NemoChonkChatOptions::default()
        }
    }

    #[test]
    fn none_single_turn_generation_prefills_empty_think() {
        let Some(tok) = tok() else {
            return;
        };
        let ids = render_nemochonk_prompt_tokens(
            &tok,
            &[NemoChonkChatMessage::User("Hi".into())],
            &none_opts(true),
        )
        .unwrap();
        assert_eq!(&ids[ids.len() - 3..], &[4, 34, 35]);
    }

    #[test]
    fn none_tool_result_generation_prefills_empty_think() {
        let Some(tok) = tok() else {
            return;
        };
        let ids = render_nemochonk_prompt_tokens(
            &tok,
            &[
                NemoChonkChatMessage::User("Hi".into()),
                NemoChonkChatMessage::Assistant {
                    content: String::new(),
                    reasoning: None,
                    tool_calls: vec![NemoChonkToolCall {
                        name: "search".into(),
                        arguments: chat(r#"{"q": "x"}"#),
                        call_id: None,
                    }],
                },
                NemoChonkChatMessage::Tool {
                    content: "found".into(),
                    call_id: Some("1".into()),
                },
            ],
            &none_opts(true),
        )
        .unwrap();
        assert_eq!(&ids[ids.len() - 3..], &[8, 34, 35]);
    }

    #[test]
    fn none_multi_turn_prefix_matches_generation_prefill() {
        let Some(tok) = tok() else {
            return;
        };
        let turn1 = render_nemochonk_prompt_tokens(
            &tok,
            &[NemoChonkChatMessage::User("Hi".into())],
            &none_opts(true),
        )
        .unwrap();
        let mut generated = tok.encode("Paris", false).unwrap();
        generated.push(tok.encode_special("</s>").unwrap());
        let mut prefix = turn1;
        prefix.extend(generated);
        let turn2 = render_nemochonk_prompt_tokens(
            &tok,
            &[
                NemoChonkChatMessage::User("Hi".into()),
                NemoChonkChatMessage::Assistant {
                    content: "Paris".into(),
                    reasoning: None,
                    tool_calls: vec![],
                },
                NemoChonkChatMessage::User("More".into()),
            ],
            &none_opts(true),
        )
        .unwrap();
        assert!(
            turn2.starts_with(&prefix),
            "turn2={turn2:?} prefix={prefix:?}"
        );
    }

    #[test]
    fn none_without_generation_prompt_omits_trailing_think() {
        let Some(tok) = tok() else {
            return;
        };
        let ids = render_nemochonk_prompt_tokens(
            &tok,
            &[NemoChonkChatMessage::User("Hi".into())],
            &none_opts(false),
        )
        .unwrap();
        assert_eq!(*ids.last().unwrap(), 4);
        assert!(!ids.ends_with(&[34, 35]));
    }

    #[test]
    fn none_assistant_history_keeps_nonempty_reasoning() {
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
                    tool_calls: vec![],
                },
            ],
            &none_opts(true),
        )
        .unwrap();
        let think = ids.iter().position(|&id| id == 34).unwrap();
        assert_eq!(&ids[think + 1..think + 2], &[11619]);
        assert_eq!(ids[think + 2], 35);
        assert_eq!(ids.iter().filter(|&&id| id == 34).count(), 1);
        assert_eq!(ids.iter().filter(|&&id| id == 35).count(), 1);
        assert_eq!(*ids.last().unwrap(), 2);
    }

    #[test]
    fn low_high_max_prompts_do_not_prefill_empty_think() {
        let Some(tok) = tok() else {
            return;
        };
        for effort in [
            NemoChonkReasoningEffort::Low,
            NemoChonkReasoningEffort::High,
            NemoChonkReasoningEffort::Max,
        ] {
            let user = render_nemochonk_prompt_tokens(
                &tok,
                &[NemoChonkChatMessage::User("Hi".into())],
                &effort_opts(effort, true),
            )
            .unwrap();
            assert_eq!(*user.last().unwrap(), 4, "{effort:?}");
            assert!(!user.ends_with(&[34, 35]), "{effort:?}");
            assert!(!user.contains(&34), "{effort:?}");
            assert!(!user.contains(&35), "{effort:?}");

            let history = render_nemochonk_prompt_tokens(
                &tok,
                &[
                    NemoChonkChatMessage::User("Hi".into()),
                    NemoChonkChatMessage::Assistant {
                        content: "Paris".into(),
                        reasoning: None,
                        tool_calls: vec![],
                    },
                    NemoChonkChatMessage::User("More".into()),
                ],
                &effort_opts(effort, true),
            )
            .unwrap();
            assert_eq!(*history.last().unwrap(), 4, "{effort:?}");
            assert!(!history.contains(&34), "{effort:?}");
            assert!(!history.contains(&35), "{effort:?}");
        }
    }

    fn tool(name: &str) -> ChatValue {
        chat(&format!(
            r#"{{"type": "function", "function": {{"name": "{name}", "description": "d"}}}}"#
        ))
    }

    #[test]
    fn shared_system_and_tools_keep_an_identical_leading_prefix() {
        let Some(tok) = tok() else {
            return;
        };
        let opts = NemoChonkChatOptions {
            tools: Some(vec![tool("search")]),
            ..NemoChonkChatOptions::default()
        };
        let first = [
            NemoChonkChatMessage::System("You are helpful.".into()),
            NemoChonkChatMessage::User("Weather in Paris?".into()),
        ];
        let second = [
            NemoChonkChatMessage::System("You are helpful.".into()),
            NemoChonkChatMessage::User("Write a haiku.".into()),
        ];
        let (a, a_len) =
            render_nemochonk_prompt_tokens_with_system_prefix_len(&tok, &first, &opts).unwrap();
        let (b, b_len) =
            render_nemochonk_prompt_tokens_with_system_prefix_len(&tok, &second, &opts).unwrap();
        assert!(a_len > 0);
        assert_eq!(a_len, b_len);
        assert_eq!(&a[..a_len], &b[..b_len]);
        assert_ne!(a, b);
        let reused = render_nemochonk_prompt_tokens_reusing_system_prefix(
            &tok,
            &second,
            &opts,
            Some(&a[..a_len]),
        )
        .unwrap();
        assert_eq!(reused, (b, b_len));
    }

    #[test]
    fn changing_system_or_tools_changes_the_leading_prefix() {
        let Some(tok) = tok() else {
            return;
        };
        let base_opts = NemoChonkChatOptions {
            tools: Some(vec![tool("search")]),
            ..NemoChonkChatOptions::default()
        };
        let base_msgs = [
            NemoChonkChatMessage::System("You are helpful.".into()),
            NemoChonkChatMessage::User("Hi".into()),
        ];
        let (base, base_len) =
            render_nemochonk_prompt_tokens_with_system_prefix_len(&tok, &base_msgs, &base_opts)
                .unwrap();
        let changed_system = [
            NemoChonkChatMessage::System("You are terse.".into()),
            NemoChonkChatMessage::User("Hi".into()),
        ];
        let (sys, sys_len) = render_nemochonk_prompt_tokens_with_system_prefix_len(
            &tok,
            &changed_system,
            &base_opts,
        )
        .unwrap();
        assert_ne!(&base[..base_len], &sys[..sys_len]);
        let tool_opts = NemoChonkChatOptions {
            tools: Some(vec![tool("lookup")]),
            ..NemoChonkChatOptions::default()
        };
        let (tools, tools_len) =
            render_nemochonk_prompt_tokens_with_system_prefix_len(&tok, &base_msgs, &tool_opts)
                .unwrap();
        assert_ne!(&base[..base_len], &tools[..tools_len]);
    }

    #[test]
    fn no_leading_system_or_tools_reports_a_zero_prefix() {
        let Some(tok) = tok() else {
            return;
        };
        let (ids, prefix) = render_nemochonk_prompt_tokens_with_system_prefix_len(
            &tok,
            &[NemoChonkChatMessage::User("Hi".into())],
            &NemoChonkChatOptions::default(),
        )
        .unwrap();
        assert_eq!(prefix, 0);
        assert_eq!(
            ids,
            render_nemochonk_prompt_tokens(
                &tok,
                &[NemoChonkChatMessage::User("Hi".into())],
                &NemoChonkChatOptions::default(),
            )
            .unwrap()
        );
        let tools = NemoChonkChatOptions {
            tools: Some(vec![tool("search")]),
            ..NemoChonkChatOptions::default()
        };
        let (_, tools_prefix) = render_nemochonk_prompt_tokens_with_system_prefix_len(
            &tok,
            &[NemoChonkChatMessage::User("Hi".into())],
            &tools,
        )
        .unwrap();
        assert!(tools_prefix > 0);
    }

    /// Text, or a control token.
    enum Piece {
        Text(&'static str),
        Token(NemoChonkControl),
    }

    fn parse(pieces: &[Piece]) -> Vec<NemoChonkStreamEvent> {
        let mut parser = NemoChonkStreamParser::new();
        let mut events = Vec::new();
        for piece in pieces {
            match piece {
                Piece::Text(text) => events.extend(parser.push(text)),
                Piece::Token(control) => parser.control(*control),
            }
        }
        parser.finish();
        events
    }

    use NemoChonkControl::{Args, EndThink, Think, ToolCalls};
    use Piece::{Text, Token};

    fn content(text: &str) -> NemoChonkStreamEvent {
        NemoChonkStreamEvent::Content(text.into())
    }

    fn call(name: &str, arguments: &str) -> NemoChonkStreamEvent {
        NemoChonkStreamEvent::ToolCall {
            name: name.into(),
            arguments: arguments.into(),
        }
    }

    #[test]
    fn stream_parser_splits_think_content_and_tools() {
        let events = parse(&[
            Token(Think), Text("plan"), Token(EndThink), Text("hello"),
            Token(ToolCalls), Text("sea"), Text("rch"), Token(Args), Text("{\"q\":"), Text(" \"x\"}done"),
            Token(ToolCalls), Text("next"), Token(Args), Text("{}"),
        ]);
        let want = [
            NemoChonkStreamEvent::Reasoning("plan".into()),
            content("hello"),
            call("search", r#"{"q": "x"}"#),
            content("done"),
            call("next", "{}"),
        ];
        assert_eq!(events, want);
    }

    #[test]
    fn stream_parser_takes_spelled_out_delimiters_as_text() {
        let prose = "Tekken writes [TOOL_CALLS]name[ARGS]{} and [THINK]a[/THINK].";
        assert_eq!(parse(&[Text(prose)]), [content(prose)]);
        let events = parse(&[Token(Think), Text("not [/THINK] yet"), Token(EndThink), Text("ok")]);
        let thought = NemoChonkStreamEvent::Reasoning("not [/THINK] yet".into());
        assert_eq!(events, [thought, content("ok")]);
    }

    #[test]
    fn stream_parser_drops_a_tool_call_that_was_cut_off() {
        assert_eq!(parse(&[Text("a"), Token(ToolCalls), Text("sea")]), [content("a")]);
        for args in ["", "{", "{\"q\": \"}\"", "{\"q\": {}", "7"] {
            let pieces = [Token(ToolCalls), Text("search"), Token(Args), Text(args)];
            assert_eq!(parse(&pieces), [], "{args}");
        }
        // The ones before it stay.
        let events = parse(&[
            Token(ToolCalls), Text("a"), Token(Args), Text("{}"),
            Token(ToolCalls), Text("b"), Token(Args), Text("{"),
        ]);
        assert_eq!(events, [call("a", "{}")]);
    }

    #[test]
    fn controls_come_from_special_token_ids_only() {
        let Some(tok) = tok() else {
            return;
        };
        for (id, control) in [(34, Think), (35, EndThink), (9, ToolCalls), (32, Args)] {
            assert_eq!(NemoChonkControl::from_token(&tok, id), Some(control));
        }
        assert_eq!(NemoChonkControl::from_token(&tok, 2), None);
        for id in tok.encode("[TOOL_CALLS]", false).unwrap() {
            assert_eq!(NemoChonkControl::from_token(&tok, id), None);
        }
    }
}
