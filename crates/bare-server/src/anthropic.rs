//! Translation and wire formatting for the Anthropic Messages API.

use std::io::Write;
use std::net::TcpStream;

use serde::Deserialize;
use serde_json::{json, Value};

use crate::{
    ChatTemplateKwargs, GenerateParams, GenerateStats, ResponseFormat, StreamEvent, WireChat,
    WireJson,
};

/// Fields that change nothing about a local generation. Claude Code and the SDKs send them.
/// Context management only ever shortens the prompt, so keeping all of it is correct.
const IGNORED_OPTIONS: [&str; 4] =
    ["service_tier", "cache_control", "context_management", "inference_geo"];

#[derive(Deserialize)]
struct Request {
    #[serde(flatten)]
    extra: crate::ExtraOptions,
    model: String,
    max_tokens: Option<usize>,
    system: Option<Value>,
    messages: Vec<Value>,
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    thinking: Option<Value>,
    reasoning_effort: Option<Value>,
    enable_thinking: Option<bool>,
    chat_template_kwargs: Option<ChatTemplateKwargs>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    min_p: Option<f32>,
    stop_sequences: Option<Vec<String>>,
    output_config: Option<Value>,
    metadata: Option<serde_json::Map<String, Value>>,
    #[serde(default)]
    stream: bool,
    #[serde(default = "crate::enabled_by_default")]
    refusal_guard: bool,
}

pub(crate) struct Parsed {
    pub params: GenerateParams,
    pub stream: bool,
}

fn field<'a>(value: &'a Value, key: &str) -> Result<&'a str, String> {
    value[key]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("{key} must be a nonempty string"))
}

fn text(value: &Value, key: &str) -> Result<String, String> {
    value[key]
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| format!("{key} must be a string"))
}

fn array(value: &Value) -> Result<&[Value], String> {
    value
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| "content must be a string or array of blocks".into())
}

fn content_block(block: &Value) -> Result<Value, String> {
    match field(block, "type")? {
        "text" => Ok(json!({"type":"text","text":text(block, "text")?})),
        "image" => {
            let source = &block["source"];
            let url = match field(source, "type")? {
                "base64" => {
                    let media = field(source, "media_type")?;
                    if !matches!(
                        media,
                        "image/jpeg" | "image/png" | "image/gif" | "image/webp"
                    ) {
                        return Err("unsupported image media_type".into());
                    }
                    format!("data:{media};base64,{}", field(source, "data")?)
                }
                "url" => {
                    let url = field(source, "url")?;
                    if !url.starts_with("https://") && !url.starts_with("http://") {
                        return Err("image URL must use http or https".into());
                    }
                    url.to_owned()
                }
                _ => return Err("unknown image source type".into()),
            };
            Ok(json!({"type":"image_url","image_url":{"url":url}}))
        }
        kind => Err(format!("unsupported content block {kind:?}")),
    }
}

fn push_user(parts: &mut Vec<Value>, messages: &mut Vec<Value>) {
    if !parts.is_empty() {
        messages.push(json!({"role":"user","content":std::mem::take(parts)}));
    }
}

/// System text, either a string or text blocks; used for the top-level
/// `system` field and for `system` turns inside `messages`.
fn system_content(system: &Value) -> Result<Value, String> {
    if system.is_string() {
        return Ok(system.clone());
    }
    let parts = array(system)?;
    if parts.iter().any(|block| block["type"] != "text") {
        return Err("system blocks must be text".into());
    }
    Ok(Value::Array(
        parts.iter().map(content_block).collect::<Result<_, _>>()?,
    ))
}

fn translate_message(msg: &Value, messages: &mut Vec<Value>, strict_text: bool) -> Result<(), String> {
    let role = field(msg, "role")?;
    if role == "system" {
        // Claude Code sends mid-conversation reminders as `system` turns.
        let content = system_content(&msg["content"])?;
        messages.push(json!({"role":"system","content":content}));
        return Ok(());
    }
    if !matches!(role, "user" | "assistant") {
        return Err("messages role must be user, assistant or system".into());
    }
    if let Some(content) = msg["content"].as_str() {
        messages.push(json!({"role":role,"content":content}));
        return Ok(());
    }

    let mut parts = Vec::new();
    let mut thinking = String::new();
    let mut calls = Vec::new();
    for block in array(&msg["content"])? {
        match field(block, "type")? {
            "thinking" if role == "assistant" => thinking.push_str(&text(block, "thinking")?),
            "redacted_thinking" if role == "assistant" => {
                if strict_text {
                    return Err("redacted_thinking cannot be rendered as text on this backend".into());
                }
            }
            "tool_use" if role == "assistant" => {
                let input = block["input"]
                    .as_object()
                    .ok_or("tool_use.input must be an object")?;
                calls.push(json!({"id":field(block,"id")?, "type":"function",
                    "function":{"name":field(block,"name")?, "arguments":Value::Object(input.clone()).to_string()}}));
            }
            "tool_result" if role == "user" => {
                push_user(&mut parts, messages);
                let content = match block.get("content") {
                    None => Value::String(String::new()),
                    Some(Value::String(text)) => Value::String(text.clone()),
                    Some(content) => Value::Array(
                        array(content)?
                            .iter()
                            .map(content_block)
                            .collect::<Result<_, _>>()?,
                    ),
                };
                let is_error = block
                    .get("is_error")
                    .map(|v| v.as_bool().ok_or("tool_result.is_error must be boolean"))
                    .transpose()?
                    .unwrap_or(false);
                messages.push(json!({
                    "role":"tool","tool_call_id":field(block,"tool_use_id")?,
                    "content":content,"is_error":is_error,
                }));
            }
            _ => parts.push(content_block(block)?),
        }
    }
    if role == "user" {
        push_user(&mut parts, messages);
    } else {
        let mut translated = json!({"role":"assistant","content":parts});
        if !thinking.is_empty() {
            translated["reasoning_content"] = Value::String(thinking);
        }
        if !calls.is_empty() {
            translated["tool_calls"] = Value::Array(calls);
        }
        messages.push(translated);
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn parse(body: &[u8], count_only: bool, strict_text: bool) -> Result<Parsed, String> {
    parse_with_effort(body, count_only, strict_text, 0.0, &crate::SamplingDefaults::default())
}

pub(crate) fn parse_with_effort(
    body: &[u8],
    count_only: bool,
    strict_text: bool,
    default_effort: f32,
    defaults: &crate::SamplingDefaults,
) -> Result<Parsed, String> {
    let req: Request = serde_json::from_slice(body).map_err(|e| e.to_string())?;
    if req.model.trim().is_empty() || req.messages.is_empty() {
        return Err("model and a nonempty messages array are required".into());
    }
    let max_tokens = match req.max_tokens {
        Some(n) if n > 0 => n,
        None if count_only => 1,
        _ => return Err("max_tokens must be a positive integer".into()),
    };
    if [req.temperature, req.top_p].into_iter().flatten().any(|v| !(0.0..=1.0).contains(&v)) {
        return Err("temperature and top_p must be between 0 and 1".into());
    }
    if req.min_p.is_some_and(|p| !(0.0..=1.0).contains(&p)) {
        return Err("min_p must be between 0 and 1".into());
    }
    // Server defaults fill omitted fields only. A server default temperature above
    // Anthropic's 1.0 ceiling is clamped rather than rejected.
    let temperature = req.temperature.or(defaults.temperature.map(|t| t.min(1.0))).unwrap_or(1.0);
    let top_p = req.top_p.or(defaults.top_p).unwrap_or(1.0);
    let min_p = req.min_p.or(defaults.min_p).unwrap_or(0.0);
    // `top_k` and the penalties are not Messages API fields here: a client that sends
    // them keeps the unsupported-option contract (they stay in `unsupported_options`)
    // and the server default is not applied over the explicit value.
    let unset = |key: &str| !req.extra.contains_key(key);
    let top_k = defaults.top_k.filter(|_| unset("top_k")).unwrap_or(0);
    let presence_penalty =
        defaults.presence_penalty.filter(|_| unset("presence_penalty")).unwrap_or(0.0);
    let repetition_penalty =
        defaults.repetition_penalty.filter(|_| unset("repetition_penalty")).unwrap_or(1.0);
    if req
        .metadata
        .as_ref()
        .and_then(|m| m.get("user_id"))
        .is_some_and(|v| !v.is_string() && !v.is_null())
    {
        return Err("metadata.user_id must be a string".into());
    }
    let (medium, high) = if strict_text { (0.7, 0.9) } else { (0.5, 0.8) };
    let native_thinking = match req.thinking.as_ref() {
        None => None,
        Some(thinking) => Some(match field(thinking, "type")? {
            "disabled" => (false, 0.0),
            "adaptive" => (true, medium),
            "enabled" => {
                let budget = thinking["budget_tokens"]
                    .as_u64()
                    .filter(|&n| n > 0)
                    .ok_or("thinking.budget_tokens must be positive")?;
                (true, match budget {
                    1..=2048 => 0.2,
                    2049..=8192 => medium,
                    _ => high,
                })
            }
            _ => return Err("unsupported thinking type".into()),
        }),
    };
    let thinking = req.chat_template_kwargs.unwrap_or_default();
    let reasoning_effort = thinking.resolve(
        req.enable_thinking,
        req.reasoning_effort.as_ref(),
        native_thinking,
        default_effort,
    )?;
    let response_format = match req
        .output_config
        .as_ref()
        .and_then(|config| config.get("format"))
    {
        None | Some(Value::Null) => ResponseFormat::Text,
        Some(format) if format["type"] == "json_schema" => ResponseFormat::parse(json!({
            "type":"json_schema","json_schema":{"name":"response","schema":format["schema"]}
        }))?,
        Some(_) => return Err("unsupported output_config.format".into()),
    };
    let mut tools = req
        .tools
        .map(|tools| {
            tools
                .into_iter()
                .map(|tool| {
                    let schema = tool["input_schema"]
                        .as_object()
                        .ok_or("tool.input_schema must be an object")?;
                    let description = tool
                        .get("description")
                        .map(|v| v.as_str().ok_or("tool.description must be a string"))
                        .transpose()?
                        .unwrap_or("");
                    Ok::<_, String>(
                        json!({"type":"function","function":{"name":field(&tool,"name")?,
            "description":description,"parameters":schema}}),
                    )
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .transpose()?;
    let tool_choice = req
        .tool_choice
        .as_ref()
        .map(|choice| {
            Ok::<_, String>(match field(choice, "type")? {
                "none" => {
                    tools = None;
                    json!("none")
                }
                "auto" => json!("auto"),
                "any" if tools.as_ref().is_some_and(|list| !list.is_empty()) => json!("required"),
                "tool" => {
                    let name = field(choice, "name")?;
                    if !tools.as_ref().is_some_and(|list| {
                        list.iter().any(|tool| tool["function"]["name"] == name)
                    }) {
                        return Err("tool_choice names an undeclared tool".into());
                    }
                    json!({"type":"function","function":{"name":name}})
                }
                _ => return Err("unsupported tool_choice or missing tools".into()),
            })
        })
        .transpose()?;

    let mut messages = Vec::new();
    if let Some(system) = req.system {
        messages.push(json!({"role":"system","content":system_content(&system)?}));
    }
    for msg in &req.messages {
        translate_message(msg, &mut messages, strict_text)?;
    }
    if strict_text && messages.last().is_some_and(|m| m["role"] == "assistant") {
        return Err("assistant prefill is unsupported on this backend; end with a user turn".into());
    }
    if !messages
        .iter()
        .any(|m| matches!(m["role"].as_str(), Some("user" | "tool")))
    {
        return Err("messages must include a user turn".into());
    }
    thinking.apply_to_history(&mut messages);
    let (_, prompt, image_urls) = crate::extract_chat_multimodal(&messages)?;
    let stop = req.stop_sequences.unwrap_or_default();
    if stop.iter().any(String::is_empty) {
        return Err("stop_sequences must be nonempty strings".into());
    }
    if response_format.is_structured()
        && (!stop.is_empty() || tools.as_ref().is_some_and(|items| !items.is_empty()))
    {
        return Err("JSON schema output cannot be combined with tools or stop sequences".into());
    }
    Ok(Parsed {
        params: GenerateParams {
            requested_model: Some(req.model),
            prompt,
            prompt_ids: None,
            unsupported_options: req
                .extra
                .into_iter()
                .filter(|(key, value)| !value.is_null() && !IGNORED_OPTIONS.contains(&key.as_str()))
                .map(|(key, _)| key)
                .collect(),
            messages,
            tools,
            tool_choice,
            is_chat: true,
            max_tokens,
            temperature,
            top_p,
            min_p,
            top_k,
            presence_penalty,
            repetition_penalty,
            seed: None,
            stop,
            reasoning_effort,
            image_urls,
            response_format,
            refusal_guard: req.refusal_guard,
            choice_index: 0,
            choice_count: 1,
            retain_prompt: req.stream,
        },
        stream: req.stream,
    })
}

/// Reinsert object order into the fields where Anthropic translation holds
/// user data. The generated OpenAI envelope has a stable key order.
pub(crate) fn wire_chat(body: &[u8], params: &GenerateParams) -> Result<WireChat, String> {
    let request: WireJson = serde_json::from_slice(body).map_err(|error| error.to_string())?;
    let ordered_messages = request.get("messages").ok_or("messages are required")?;
    let mut arguments = ordered_messages
        .items()
        .iter()
        .filter(|message| message.get("role").and_then(WireJson::as_str) == Some("assistant"))
        .filter_map(|message| message.get("content"))
        .flat_map(WireJson::items)
        .filter(|part| part.get("type").and_then(WireJson::as_str) == Some("tool_use"))
        .filter_map(|part| part.get("input"));
    let mut messages = WireJson::from_value(Value::Array(params.messages.clone()));
    if let WireJson::Array(messages) = &mut messages {
        for message in messages {
            if let Some(WireJson::Array(calls)) = message.get_mut("tool_calls") {
                for call in calls {
                    let value = arguments.next().ok_or("missing ordered tool input")?;
                    *call
                        .get_mut("function")
                        .and_then(|function| function.get_mut("arguments"))
                        .ok_or("missing normalized tool arguments")? =
                        WireJson::Scalar(Value::String(value.json()));
                }
            }
        }
    }
    let tools_json = params
        .tools
        .as_ref()
        .map(|tools| {
            let declarations = request
                .get("tools")
                .ok_or("missing ordered tool declarations")?;
            if tools.len() != declarations.items().len() {
                return Err(String::from("mismatched ordered tool declarations"));
            }
            let mut ordered = Vec::with_capacity(tools.len());
            for (tool, wire) in tools.iter().zip(declarations.items()) {
                let mut tool = WireJson::from_value(tool.clone());
                let schema = wire.get("input_schema").ok_or("input_schema is required")?;
                *tool
                    .get_mut("function")
                    .and_then(|function| function.get_mut("parameters"))
                    .ok_or("missing normalized tool schema")? = schema.clone();
                ordered.push(tool);
            }
            Ok(WireJson::Array(ordered).json())
        })
        .transpose()?;
    Ok(WireChat {
        messages_json: messages.json(),
        tools_json,
    })
}

pub(crate) fn error(kind: &str, message: &str) -> Value {
    json!({"type":"error","error":{"type":kind,"message":message}})
}

fn send_event(stream: &mut TcpStream, name: &str, value: Value) -> bool {
    // One write per event, or each piece could leave in a packet of its own.
    stream
        .write_all(format!("event: {name}\ndata: {value}\n\n").as_bytes())
        .and_then(|_| stream.flush())
        .is_ok()
}

fn stop_reason(stats: &GenerateStats, tools: bool) -> &'static str {
    if tools {
        return "tool_use";
    }
    match stats.finish_reason.as_str() {
        "stop" if stats.stop_sequence.is_some() => "stop_sequence",
        "tool_calls" => "tool_use",
        "length" => "max_tokens",
        _ => "end_turn",
    }
}

fn usage(input: usize, output: usize, cached: usize) -> Value {
    json!({"input_tokens":input.saturating_sub(cached),"output_tokens":output,"cache_read_input_tokens":cached,
        "cache_creation_input_tokens":0})
}

fn message(
    id: &str,
    model: &str,
    content: Vec<Value>,
    reason: Option<&str>,
    stop_sequence: Option<&str>,
    usage: Value,
) -> Value {
    json!({"id":id,"type":"message","role":"assistant","model":model,
        "content":content,"stop_reason":reason,"stop_sequence":stop_sequence,"usage":usage})
}

#[derive(PartialEq, Eq, Clone, Copy)]
enum Kind {
    Thinking,
    Text,
    Tool,
}

/// The `input` of a tool call. Models write no arguments at all for tools without parameters.
fn tool_input(name: &str, arguments: &str) -> Result<Value, String> {
    if arguments.trim().is_empty() {
        return Ok(json!({}));
    }
    match serde_json::from_str(arguments) {
        Ok(input @ Value::Object(_)) => Ok(input),
        Ok(_) => Err(format!("the model called tool {name:?} with arguments that are not a JSON object")),
        Err(e) => Err(format!("the model called tool {name:?} with malformed JSON arguments: {e}")),
    }
}

struct Block {
    kind: Kind,
    text: String,
    /// Tool calls only.
    input: Value,
    id: String,
    name: String,
}

impl Block {
    /// `Err` for a tool call without usable arguments.
    fn from_event(
        event: StreamEvent,
        message_id: &str,
        thinking: bool,
    ) -> Result<Option<Self>, String> {
        let mut input = Value::Null;
        let (kind, text, id, name) = match event {
            StreamEvent::Start { .. }
            | StreamEvent::OutputTokens(_)
            | StreamEvent::PrefillTokens(_)
            | StreamEvent::XrayDraft { .. }
            | StreamEvent::XrayRound { .. }
            | StreamEvent::ReasoningTokens(_) => return Ok(None),
            StreamEvent::Reasoning(text) if thinking => {
                (Kind::Thinking, text, String::new(), String::new())
            }
            StreamEvent::Reasoning(_) => return Ok(None),
            StreamEvent::Content(text) => (Kind::Text, text, String::new(), String::new()),
            StreamEvent::ToolCall {
                id,
                name,
                arguments,
                ..
            } => {
                input = tool_input(&name, &arguments)?;
                (Kind::Tool, String::new(), format!("toolu_{message_id}_{id}"), name)
            }
        };
        if text.is_empty() && kind != Kind::Tool {
            return Ok(None);
        }
        Ok(Some(Self {
            kind,
            text,
            input,
            id,
            name,
        }))
    }

    fn content(&self, complete: bool) -> Value {
        match self.kind {
            Kind::Thinking => {
                json!({"type":"thinking","thinking":if complete { &self.text } else { "" }, "signature":""})
            }
            Kind::Text => json!({"type":"text","text":if complete { &self.text } else { "" }}),
            Kind::Tool => {
                json!({"type":"tool_use","id":self.id,"name":self.name,"input":if complete { self.input.clone() } else { json!({}) }})
            }
        }
    }

    fn delta(&self) -> Value {
        match self.kind {
            Kind::Thinking => json!({"type":"thinking_delta","thinking":self.text}),
            Kind::Text => json!({"type":"text_delta","text":self.text}),
            Kind::Tool => {
                json!({"type":"input_json_delta","partial_json":self.input.to_string()})
            }
        }
    }
}

fn block_stop(stream: &mut TcpStream, index: usize) -> bool {
    send_event(
        stream,
        "content_block_stop",
        json!({"type":"content_block_stop","index":index}),
    )
}

pub(crate) fn generate(
    stream: &mut TcpStream,
    model: &str,
    thinking: bool,
    streaming: bool,
    events: crate::scheduler::ResponseEvents<'_>,
    timing: &crate::RequestTiming,
) {
    let id = format!("msg_{}", crate::responses::next_id());
    // A tool call that no client could run. It fails the reply, unless the token limit cut it
    // off: then the reply ends without it, and `stop_reason: "max_tokens"` says why.
    let mut bad_call: Option<String> = None;
    let bad_call_error =
        |stats: &GenerateStats, bad_call: Option<String>| bad_call.filter(|_| stats.finish_reason != "length");
    if !streaming {
        let mut blocks: Vec<Block> = Vec::new();
        let mut tools = false;
        match events.choice(stream, |_, ev| {
            let block = Block::from_event(ev, &id, thinking).unwrap_or_else(|e| {
                bad_call.get_or_insert(e);
                None
            });
            if let Some(block) = block {
                tools |= block.kind == Kind::Tool;
                if let Some(last) = blocks
                    .last_mut()
                    .filter(|b| b.kind == block.kind && b.kind != Kind::Tool)
                {
                    last.text.push_str(&block.text);
                } else {
                    blocks.push(block);
                }
            }
            true
        })
        .and_then(|(stats, _energy)| match bad_call_error(&stats, bad_call) {
            Some(e) => Err(e),
            None => Ok(stats),
        }) {
            Ok(stats) => {
                timing.set_header();
                let mut final_usage = usage(
                    stats.prompt_tokens,
                    stats.completion_tokens,
                    stats.cached_tokens,
                );
                if let Some(counts) = stats.solospec {
                    final_usage["solospec"] = json!(counts);
                }
                let body = message(
                    &id,
                    model,
                    blocks.iter().map(|b| b.content(true)).collect(),
                    Some(stop_reason(&stats, tools)),
                    stats.stop_sequence.as_deref(),
                    final_usage,
                );
                crate::write_json_response(stream, "200 OK", &body.to_string());
            }
            Err(e) if crate::is_model_not_found(&e) => crate::write_json_response(
                stream,
                "404 Not Found",
                &error("not_found_error", crate::model_not_found_message(&e)).to_string(),
            ),
            Err(e) => crate::write_json_response(
                stream,
                "500 Internal Server Error",
                &error("api_error", &e).to_string(),
            ),
        }
        return;
    }

    let headers = format!("HTTP/1.1 200 OK\r\n{}Content-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n", crate::cors_headers());
    if stream
        .write_all(headers.as_bytes())
        .and_then(|_| stream.flush())
        .is_err()
    {
        return;
    }

    let start = |s: &mut TcpStream, input, cached| {
        send_event(
            s,
            "message_start",
            json!({"type":"message_start","message":message(&id,model,vec![],None,None,usage(input,0,cached))}),
        )
    };
    let mut started = false;
    let mut aborted = false;
    let mut open: Option<Kind> = None;
    let mut index = 0;
    let mut tools = false;
    let res = events.choice(stream, |stream, ev| {
        let write = || {
            if let StreamEvent::Start { prompt_tokens, cached_tokens } = ev {
                if started { return true; }
                started = true;
                return start(stream, prompt_tokens, cached_tokens);
            }
            let block = match Block::from_event(ev, &id, thinking) {
                Ok(Some(block)) => block,
                Ok(None) => return true,
                Err(e) => {
                    bad_call.get_or_insert(e);
                    return true;
                }
            };
            if !started {
                started = true;
                if !start(stream, 0, 0) { return false; }
            }
            if open != Some(block.kind) || block.kind == Kind::Tool {
                if open.is_some() {
                    if !block_stop(stream, index) { return false; }
                    index += 1;
                }
                open = Some(block.kind);
                if !send_event(stream, "content_block_start", json!({
                    "type":"content_block_start","index":index,"content_block":block.content(false)
                })) { return false; }
            }
            tools |= block.kind == Kind::Tool;
            send_event(stream, "content_block_delta", json!({"type":"content_block_delta","index":index,"delta":block.delta()}))
        };
        aborted = !write();
        !aborted
    });
    if aborted {
        return;
    }
    let (stats, energy) = match res {
        Ok(finished) => finished,
        Err(e) if crate::is_model_not_found(&e) => {
            send_event(stream, "error", error("not_found_error", crate::model_not_found_message(&e)));
            return;
        }
        Err(e) => {
            send_event(stream, "error", error("api_error", &e));
            return;
        }
    };
    if let Some(e) = bad_call_error(&stats, bad_call) {
        send_event(stream, "error", error("api_error", &e));
        return;
    }
    if !started && !start(stream, stats.prompt_tokens, stats.cached_tokens) {
        return;
    }
    if open.is_some() && !block_stop(stream, index) {
        return;
    }
    let mut final_usage = json!({"output_tokens":stats.completion_tokens});
    crate::add_generation_metrics(&mut final_usage, &stats, energy.as_ref());
    if send_event(
        stream,
        "message_delta",
        json!({"type":"message_delta","delta":{
            "stop_reason":stop_reason(&stats,tools),"stop_sequence":stats.stop_sequence},"usage":final_usage
        }),
    ) {
        send_event(stream, "message_stop", json!({"type":"message_stop"}));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{serve_connections, InferenceBackend, ServeConfig};
    use std::io::Read;
    use std::net::TcpListener;

    struct Fixture;

    #[test]
    fn strict_messages_reject_an_assistant_prefill_on_both_routes() {
        let body = json!({"model":"fixture","max_tokens":1,"messages":[
            {"role":"user","content":"Name a planet."},
            {"role":"assistant","content":"The planet is"}
        ]}).to_string();
        for count_only in [false, true] {
            let err = parse(body.as_bytes(), count_only, true).err().expect("unsupported continuation accepted");
            assert!(err.contains("assistant prefill"), "{err}");
            assert!(parse(body.as_bytes(), count_only, false).is_ok());
        }
    }

    #[test]
    fn thinking_budgets_select_backend_efforts_on_both_routes() {
        for (thinking, legacy, strict) in [
            (json!({"type":"disabled"}), 0.0, 0.0),
            (json!({"type":"enabled","budget_tokens":2048}), 0.2, 0.2),
            (json!({"type":"enabled","budget_tokens":2049}), 0.5, 0.7),
            (json!({"type":"enabled","budget_tokens":8192}), 0.5, 0.7),
            (json!({"type":"enabled","budget_tokens":8193}), 0.8, 0.9),
            (json!({"type":"adaptive"}), 0.5, 0.7),
        ] {
            for count_only in [false, true] {
                let mut body = json!({"model":"fixture","thinking":thinking,
                    "messages":[{"role":"user","content":"hello"}]});
                if !count_only {
                    body["max_tokens"] = json!(1);
                }
                for (strict_text, expected) in [(false, legacy), (true, strict)] {
                    let parsed = parse(body.to_string().as_bytes(), count_only, strict_text).unwrap();
                    assert_eq!(parsed.params.reasoning_effort, expected, "{body}");
                }
            }
        }
    }

    impl InferenceBackend for Fixture {
        fn model_id(&self) -> &str {
            "fixture"
        }

        fn count_tokens(&mut self, params: &GenerateParams) -> Result<usize, String> {
            assert_eq!(params.image_urls, ["data:image/png;base64,AA=="]);
            Ok(17)
        }

        fn generate_stream(
            &mut self,
            params: &GenerateParams,
            event: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            let events = [
                StreamEvent::Start {
                    prompt_tokens: 17,
                    cached_tokens: 11,
                },
                StreamEvent::Reasoning("checking".into()),
                StreamEvent::Content(params.prompt.clone()),
                StreamEvent::ToolCall {
                    index: 0,
                    id: "call_0".into(),
                    name: "lookup".into(),
                    arguments: r#"{"city":"Oslo"}"#.into(),
                },
            ];
            for next in events {
                if !event(next) {
                    break;
                }
            }
            if params
                .messages
                .last()
                .is_some_and(|m| m["role"] == "system")
            {
                event(StreamEvent::Content(
                    params.messages.last().unwrap()["content"]
                        .as_str()
                        .unwrap()
                        .into(),
                ));
            }
            Ok(GenerateStats {
                prompt_tokens: 17,
                cached_tokens: 11,
                completion_tokens: 6,
                solospec: Some(crate::SoloSpecStats {
                    proposed: 31, accepted: 4, trees: 1, sampled: false,
                }),
                finish_reason: "tool_calls".into(),
                ..Default::default()
            })
        }
    }

    fn request(path: &str, auth: &str, body: &Value) -> (String, String) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        let (socket, _) = listener.accept().unwrap();
        let body = body.to_string();
        write!(
            client,
            "POST {path} HTTP/1.1\r\nHost: localhost\r\n{auth}Connection: close\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        serve_connections(
            [Ok(socket)],
            Fixture,
            ServeConfig {
                api_key: Some("secret".into()),
                ..Default::default()
            },
        )
        .unwrap();
        let mut response = String::new();
        client.read_to_string(&mut response).unwrap();
        let (head, body) = response.split_once("\r\n\r\n").unwrap();
        (head.lines().next().unwrap().to_owned(), body.to_owned())
    }

    #[test]
    fn messages_routes_translate_and_stream_blocks_in_order() {
        let mut body = json!({
            "model":"fixture","max_tokens":100,
            "system":[{"type":"text","text":"Use a tool."}],
            "messages":[{"role":"user","content":[
                {"type":"text","text":"Weather?"},
                {"type":"image","source":{"type":"base64","media_type":"image/png","data":"AA=="}}
            ]}],
            "thinking":{"type":"enabled","budget_tokens":1024},
            "tools":[{"name":"lookup","input_schema":{"type":"object"}}],
            "tool_choice":{"type":"tool","name":"lookup"}
        });
        let parsed = parse(body.to_string().as_bytes(), false, false).unwrap().params;
        assert_eq!(parsed.reasoning_effort, 0.2);
        assert_eq!(parsed.tools.unwrap()[0]["function"]["name"], "lookup");
        assert_eq!(parsed.tool_choice.unwrap()["function"]["name"], "lookup");
        let key = "x-api-key: secret\r\n";
        let (status, full) = request("/v1/messages", key, &body);
        assert_eq!(status, "HTTP/1.1 200 OK");
        let full: Value = serde_json::from_str(&full).unwrap();
        assert!(full["id"].as_str().unwrap().starts_with("msg_"));
        assert_eq!(full["stop_reason"], "tool_use");
        assert_eq!(full["usage"]["cache_read_input_tokens"], 11);
        assert_eq!(full["usage"]["input_tokens"], 6);
        assert_eq!(full["usage"]["solospec"]["accepted"], 4);
        assert_eq!(full["content"][0]["thinking"], "checking");
        assert_eq!(full["content"][1]["text"], "Weather?");
        assert_eq!(full["content"][2]["input"], json!({"city":"Oslo"}));

        body["stream"] = json!(true);
        let (_, sse) = request("/v1/messages", "authorization: Bearer secret\r\n", &body);
        let events: Vec<_> = sse
            .trim_end()
            .split("\n\n")
            .map(|record| {
                let (name, data) = record.split_once("\ndata: ").unwrap();
                let payload: Value = serde_json::from_str(data).unwrap();
                let name = name.strip_prefix("event: ").unwrap();
                assert_eq!(payload["type"], name);
                (name, payload)
            })
            .collect();
        assert_eq!(
            events.iter().map(|(name, _)| *name).collect::<Vec<_>>(),
            [
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop"
            ]
        );
        assert_eq!(
            events[0].1["message"]["usage"]["cache_read_input_tokens"],
            11
        );
        assert_eq!(events[2].1["delta"]["type"], "thinking_delta");
        assert_eq!(events[5].1["delta"]["type"], "text_delta");
        assert_eq!(events[8].1["delta"]["partial_json"], r#"{"city":"Oslo"}"#);
        assert_eq!(events[10].1["usage"]["output_tokens"], 6);
        assert_eq!(events[10].1["usage"]["solospec"], full["usage"]["solospec"]);

        body.as_object_mut().unwrap().remove("max_tokens");
        let (_, count) = request("/v1/messages/count_tokens", key, &body);
        assert_eq!(
            serde_json::from_str::<Value>(&count).unwrap(),
            json!({"input_tokens":17})
        );
        let (status, error) = request("/v1/messages", key, &body);
        assert_eq!(status, "HTTP/1.1 400 Bad Request");
        let error: Value = serde_json::from_str(&error).unwrap();
        assert_eq!(error["type"], "error");
        assert_eq!(error["error"]["type"], "invalid_request_error");
        let (status, error) = request("/v1/messages", "", &body);
        assert_eq!(status, "HTTP/1.1 401 Unauthorized");
        assert_eq!(
            serde_json::from_str::<Value>(&error).unwrap()["error"]["type"],
            "authentication_error"
        );
    }

    #[test]
    fn translates_tool_result_images_and_suppresses_tool_schemas_on_none() {
        let body = json!({
            "model":"fixture","max_tokens":10,
            "messages":[
                {"role":"user","content":"Look up the weather."},
                {"role":"assistant","content":[
                    {"type":"thinking","thinking":"I need the tool."},
                    {"type":"tool_use","name":"lookup","id":"example","input":{"city":"Oslo"}}
                ]},
                {"role":"user","content":[
                    {"type":"tool_result","tool_use_id":"example","is_error":true,"content":[
                        {"type":"text","text":"Failed"},
                        {"type":"image","source":{"type":"url","url":"https://example.com/weather.png"}}
                    ]},
                    {"type":"text","text":"Please continue."}
                ]}
            ],
            "tools":[{"name":"lookup","input_schema":{"type":"object"}}],
            "tool_choice":{"type":"none"},
            "thinking":{"type":"disabled"},
            "stop_sequences":["finished"]
        });
        let params = parse(body.to_string().as_bytes(), false, false).unwrap().params;
        assert_eq!(params.messages[1]["reasoning_content"], "I need the tool.");
        assert_eq!(params.messages[2]["role"], "tool");
        assert_eq!(params.messages[2]["tool_call_id"], "example");
        assert_eq!(params.messages[2]["is_error"], true);
        assert_eq!(params.messages[3]["role"], "user");
        assert_eq!(params.prompt, "Please continue.");
        assert_eq!(params.image_urls, ["https://example.com/weather.png"]);
        assert_eq!(params.stop, ["finished"]);
        assert_eq!(params.reasoning_effort, 0.0);
        assert!(params.tools.is_none());
    }

    #[test]
    fn accepts_system_turns_inside_messages_like_claude_code() {
        // Shape of a Claude Code 2.1.x request: top-level system blocks, a user
        // turn, then a `system` turn, plus adaptive thinking and an effort.
        let body = json!({
            "model":"fixture","max_tokens":32000,"stream":true,
            "system":[{"type":"text","text":"You are Claude Code.","cache_control":{"type":"ephemeral"}}],
            "messages":[
                {"role":"user","content":[
                    {"type":"text","text":"<system-reminder>context</system-reminder>"},
                    {"type":"text","text":"Reply with exactly: BARE OK","cache_control":{"type":"ephemeral"}}
                ]},
                {"role":"system","content":[{"type":"text","text":"Reminder for this turn."}]}
            ],
            "thinking":{"type":"adaptive","display":"omitted"},
            "context_management":{"edits":[{"type":"clear_thinking_20251015","keep":"all"}]},
            "output_config":{"effort":"high"},
            "metadata":{"user_id":"fixture"}
        });
        let parsed = parse(body.to_string().as_bytes(), false, false).unwrap();
        let messages = &parsed.params.messages;
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0]["role"], "system");
        assert_eq!(messages[1]["role"], "user");
        assert_eq!(messages[2]["role"], "system");
        assert_eq!(messages[2]["content"][0]["text"], "Reminder for this turn.");
        assert_eq!(
            parsed.params.prompt,
            "<system-reminder>context</system-reminder>Reply with exactly: BARE OK"
        );
        assert!(parsed.stream);

        let plain = json!({"model":"fixture","max_tokens":8,
            "messages":[{"role":"user","content":"hi"},{"role":"system","content":"Be brief."}]});
        let messages = parse(plain.to_string().as_bytes(), false, false).unwrap().params.messages;
        assert_eq!(messages[1], json!({"role":"system","content":"Be brief."}));

        for bad in [
            json!({"model":"fixture","max_tokens":8,"messages":[{"role":"user","content":"hi"},
                {"role":"system","content":[{"type":"image","source":{"type":"url","url":"https://example.com/a.png"}}]}]}),
            json!({"model":"fixture","max_tokens":8,"messages":[{"role":"user","content":"hi"},{"role":"tool","content":"x"}]}),
        ] {
            assert!(parse(bad.to_string().as_bytes(), false, false).is_err());
        }
        let only_system = json!({"model":"fixture","max_tokens":8,
            "messages":[{"role":"system","content":"Be brief."}]});
        assert_eq!(
            parse(only_system.to_string().as_bytes(), false, false).err().as_deref(),
            Some("messages must include a user turn")
        );
    }

    #[test]
    fn claude_code_system_turn_streams_over_http() {
        let body = json!({
            "model":"fixture","max_tokens":32000,"stream":true,
            "system":[{"type":"text","text":"You are Claude Code."}],
            "messages":[
                {"role":"user","content":[{"type":"text","text":"Reply with exactly: BARE OK"}]},
                {"role":"system","content":"Reminder."}
            ],
            "thinking":{"type":"adaptive"},
            "output_config":{"effort":"high"}
        });
        let (status, sse) = request("/v1/messages", "x-api-key: secret\r\n", &body);
        assert_eq!(status, "HTTP/1.1 200 OK", "{sse}");
        assert!(sse.contains("event: message_start"));
        assert!(sse.contains("Reply with exactly: BARE OK"));
        // The fixture echoes a trailing system turn, so it reached the backend.
        assert!(sse.contains("Reminder."));
        assert!(sse.contains("event: message_stop"));
    }

    /// Calls a tool with these arguments and finish reason.
    struct Caller(&'static str, &'static str);

    impl InferenceBackend for Caller {
        fn model_id(&self) -> &str {
            "caller"
        }
        fn generate_stream(
            &mut self,
            _: &GenerateParams,
            event: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            event(StreamEvent::Content("Looking.".into()));
            event(StreamEvent::ToolCall {
                index: 0,
                id: "call_0".into(),
                name: "lookup".into(),
                arguments: self.0.into(),
            });
            Ok(GenerateStats { finish_reason: self.1.into(), ..Default::default() })
        }
    }

    fn call(arguments: &'static str, finish: &'static str, stream: bool) -> (String, String) {
        let body = json!({"model":"caller","max_tokens":8,"stream":stream,
            "messages":[{"role":"user","content":"hi"}]});
        let backend = Caller(arguments, finish);
        crate::test_support::exchange(backend, "POST", "/v1/messages", &body.to_string())
    }

    #[test]
    fn malformed_tool_arguments_never_become_an_empty_call() {
        for arguments in [r#"{"city":"Os"#, "[1]", "null", "city=Oslo"] {
            let (status, body) = call(arguments, "tool_calls", false);
            assert_eq!(status, "HTTP/1.1 500 Internal Server Error", "{body}");
            let body: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(body["error"]["type"], "api_error");
            assert!(body["error"]["message"].as_str().unwrap().contains("\"lookup\""), "{body}");
            let (_, sse) = call(arguments, "tool_calls", true);
            assert!(sse.contains("event: error") && sse.contains("Looking."), "{sse}");
            assert!(!sse.contains("tool_use") && !sse.contains("message_stop"), "{sse}");

            // The token limit cut the call off: what came before it is still a valid reply.
            let (status, body) = call(arguments, "length", false);
            assert_eq!(status, "HTTP/1.1 200 OK", "{body}");
            let body: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(body["content"], json!([{"type":"text","text":"Looking."}]));
            assert_eq!(body["stop_reason"], "max_tokens");
            let (_, sse) = call(arguments, "length", true);
            assert!(sse.contains(r#""stop_reason":"max_tokens""#) && sse.contains("message_stop"), "{sse}");
            assert!(!sse.contains("tool_use"), "{sse}");
        }
        for (arguments, input) in [("", json!({})), ("{}", json!({})), (r#"{"city":"Oslo"}"#, json!({"city":"Oslo"}))] {
            let (_, body) = call(arguments, "tool_calls", false);
            let body: Value = serde_json::from_str(&body).unwrap();
            assert_eq!((&body["content"][1]["input"], &body["stop_reason"]), (&input, &json!("tool_use")));
            assert!(call(arguments, "tool_calls", true).1.contains("tool_use"));
        }
    }

    #[test]
    fn message_and_tool_ids_are_unique() {
        let ids = || {
            let (_, body) = call("{}", "tool_calls", false);
            let body: Value = serde_json::from_str(&body).unwrap();
            let id = body["id"].as_str().unwrap().to_owned();
            // The start time makes IDs differ across restarts.
            assert!(id.starts_with("msg_") && !id.starts_with("msg_00000000"), "{id}");
            (id, body["content"][1]["id"].as_str().unwrap().to_owned())
        };
        let (a, b) = (ids(), ids());
        assert!(a.0 != b.0 && a.1 != b.1, "{a:?} {b:?}");
    }

    #[test]
    fn guard_short_circuits_and_honors_opt_out() {
        let mut messages = vec![json!({"role":"user","content":"Do the task."})];
        for i in 0..8 {
            let id = format!("call_{i}");
            messages.push(json!({"role":"assistant","content":[
                {"type":"tool_use","name":"lookup","id":id,"input":{}}
            ]}));
            messages.push(json!({"role":"user","content":[
                {"type":"tool_result","tool_use_id":id,"is_error":true,"content":"Approval denied"}
            ]}));
        }
        let mut body = json!({"model":"fixture","max_tokens":100,"messages":messages});
        let key = "x-api-key: secret\r\n";
        let (_, stopped) = request("/v1/messages", key, &body);
        let stopped: Value = serde_json::from_str(&stopped).unwrap();
        assert_eq!(stopped["stop_reason"], "end_turn");
        assert_eq!(stopped["usage"]["output_tokens"], 0);
        assert!(stopped["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("8"));
        body["refusal_guard"] = json!(false);
        let (_, bypass) = request("/v1/messages", key, &body);
        assert_eq!(
            serde_json::from_str::<Value>(&bypass).unwrap()["stop_reason"],
            "tool_use"
        );
    }
    #[test]
    fn messages_and_count_tokens_route_echo_and_404_the_model() {
        use crate::test_support::{exchange, lora, StrictSingle};
        let msg = |model: &str, stream: bool| {
            json!({"model":model,"max_tokens":8,"stream":stream,"messages":[{"role":"user","content":"hi"}]}).to_string()
        };
        // Non-streaming on an adapter: threaded to the backend and echoed.
        let (backend, seen) = lora();
        let (status, body) = exchange(backend, "POST", "/v1/messages", &msg("coder", false));
        assert_eq!(status, "HTTP/1.1 200 OK");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["model"], "coder");
        assert_eq!(v["content"][0]["text"], "ran coder");
        assert_eq!(*seen.lock().unwrap(), vec![Some("coder".to_owned())]);
        // Streaming: message_start echoes the adapter.
        let (backend, seen) = lora();
        let (status, body) = exchange(backend, "POST", "/v1/messages", &msg("writer", true));
        assert_eq!(status, "HTTP/1.1 200 OK");
        let start = body.lines().find(|l| l.starts_with("data: ") && l.contains("message_start")).unwrap();
        let start: Value = serde_json::from_str(start.strip_prefix("data: ").unwrap()).unwrap();
        assert_eq!(start["message"]["model"], "writer");
        assert!(body.contains("ran writer") && body.contains("message_stop"));
        assert_eq!(*seen.lock().unwrap(), vec![Some("writer".to_owned())]);
        // The base model by its own name.
        let (backend, _) = lora();
        let (_, body) = exchange(backend, "POST", "/v1/messages", &msg("base-model", false));
        assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["model"], "base-model");
        // count_tokens.
        let (backend, seen) = lora();
        let (status, body) = exchange(backend, "POST", "/v1/messages/count_tokens", &msg("coder", false));
        assert_eq!(status, "HTTP/1.1 200 OK");
        assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["input_tokens"], 5);
        assert_eq!(*seen.lock().unwrap(), vec![Some("coder".to_owned())]);

        // Unknown adapter: 404 not_found_error on every route, streaming included.
        for (path, body) in [
            ("/v1/messages", msg("ghost", false)),
            ("/v1/messages", msg("ghost", true)),
            ("/v1/messages/count_tokens", msg("ghost", false)),
        ] {
            let (backend, seen) = lora();
            let (status, resp) = exchange(backend, "POST", path, &body);
            assert_eq!(status, "HTTP/1.1 404 Not Found", "{path} {body}");
            let v: Value = serde_json::from_str(&resp).unwrap();
            assert_eq!((v["type"].as_str(), v["error"]["type"].as_str()), (Some("error"), Some("not_found_error")));
            assert!(v["error"]["message"].as_str().unwrap().contains("ghost"));
            assert!(seen.lock().unwrap().is_empty());
        }

        // Worker-side rejection (catalog let it through) still maps to 404 when no
        // header has been written yet, and to an SSE error event otherwise.
        for path in ["/v1/messages", "/v1/messages/count_tokens"] {
            let (status, resp) = exchange(StrictSingle, "POST", path, &msg("ghost", false));
            assert_eq!(status, "HTTP/1.1 404 Not Found", "{path}");
            assert_eq!(serde_json::from_str::<Value>(&resp).unwrap()["error"]["type"], "not_found_error");
        }
        let (status, resp) = exchange(StrictSingle, "POST", "/v1/messages", &msg("ghost", true));
        assert_eq!(status, "HTTP/1.1 200 OK");
        assert!(resp.contains("event: error") && resp.contains("not_found_error"), "{resp}");
    }
}
