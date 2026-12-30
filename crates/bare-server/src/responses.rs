//! Translation and wire formatting for the OpenAI Responses API.
//!
//! The server keeps no conversation state: every request carries its full history
//! in `input`, which is translated to the internal chat message format.

use std::io::Write;
use std::net::TcpStream;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Deserialize;
use serde_json::{json, Value};

use crate::scheduler::{DecodeGpuEnergy, ModelEcho};
use crate::{GenerateParams, GenerateStats, ResponseFormat, StreamEvent, WireChat, WireJson};

/// Fields that change nothing about a stateless, local generation. SDKs and agents
/// send them routinely, so they are accepted instead of reported as unsupported.
const IGNORED_OPTIONS: [&str; 9] = [
    "store",
    "truncation",
    "user",
    "include",
    "service_tier",
    "prompt_cache_key",
    "prompt_cache_retention",
    "safety_identifier",
    "max_tool_calls",
];

#[derive(Deserialize)]
struct Request {
    #[serde(flatten)]
    extra: crate::ExtraOptions,
    model: Option<String>,
    instructions: Option<String>,
    input: Value,
    max_output_tokens: Option<Value>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i64>,
    min_p: Option<f32>,
    presence_penalty: Option<f32>,
    repetition_penalty: Option<f32>,
    seed: Option<u64>,
    reasoning: Option<serde_json::Map<String, Value>>,
    reasoning_effort: Option<Value>,
    enable_thinking: Option<bool>,
    chat_template_kwargs: Option<Value>,
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    parallel_tool_calls: Option<bool>,
    text: Option<serde_json::Map<String, Value>>,
    stop: Option<Value>,
    stream: Option<bool>,
    refusal_guard: Option<bool>,
    metadata: Option<serde_json::Map<String, Value>>,
    previous_response_id: Option<Value>,
    conversation: Option<Value>,
    background: Option<bool>,
}

pub(crate) struct Parsed {
    pub params: GenerateParams,
    pub stream: bool,
    /// Request settings repeated on every `response` object.
    pub echo: Value,
}

fn field<'a>(value: &'a Value, key: &str) -> Result<&'a str, String> {
    value[key]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("{key} must be a nonempty string"))
}

fn text<'a>(value: &'a Value, key: &str) -> Result<&'a str, String> {
    value[key].as_str().ok_or_else(|| format!("{key} must be a string"))
}

fn content_part(part: &Value) -> Result<Value, String> {
    match field(part, "type")? {
        "input_text" | "output_text" | "text" => Ok(json!({"type":"text","text":text(part, "text")?})),
        "input_image" | "image_url" => {
            let image = &part["image_url"];
            let url = image
                .as_str()
                .or_else(|| image["url"].as_str())
                .filter(|url| !url.is_empty())
                .ok_or("image content needs an image_url; uploaded files are unavailable")?;
            Ok(json!({"type":"image_url","image_url":{"url":url}}))
        }
        kind => Err(format!("unsupported content part {kind:?}")),
    }
}

/// A string, or an array of text and image parts.
fn content(value: &Value) -> Result<Value, String> {
    match value {
        Value::String(_) => Ok(value.clone()),
        Value::Array(parts) => Ok(Value::Array(parts.iter().map(content_part).collect::<Result<_, _>>()?)),
        _ => Err("content must be a string or an array of content parts".into()),
    }
}

fn system_content(value: &Value) -> Result<Value, String> {
    let content = content(value)?;
    if content.as_array().is_some_and(|parts| parts.iter().any(|part| part["type"] != "text")) {
        return Err("system and developer messages must be text".into());
    }
    Ok(content)
}

fn assistant_text(value: &Value) -> Result<String, String> {
    if let Some(text) = value.as_str() {
        return Ok(text.to_owned());
    }
    value
        .as_array()
        .ok_or("content must be a string or an array of content parts")?
        .iter()
        .map(|part| match field(part, "type")? {
            "output_text" | "input_text" | "text" => text(part, "text"),
            "refusal" => text(part, "refusal"),
            kind => Err(format!("unsupported assistant content part {kind:?}")),
        })
        .collect()
}

/// Plain reasoning text, or `None` for items that only carry `encrypted_content`.
fn reasoning_text(item: &Value) -> Result<Option<String>, String> {
    for (key, kind, separator) in [("content", "reasoning_text", ""), ("summary", "summary_text", "\n\n")] {
        let parts = match &item[key] {
            Value::Null => continue,
            Value::Array(parts) => parts,
            _ => return Err(format!("reasoning {key} must be an array")),
        };
        let parts = parts
            .iter()
            .map(|part| {
                if part["type"] != kind {
                    return Err(format!("reasoning {key} parts must have type {kind:?}"));
                }
                text(part, "text")
            })
            .collect::<Result<Vec<_>, _>>()?;
        let joined = parts.join(separator);
        if !joined.is_empty() {
            return Ok(Some(joined));
        }
    }
    Ok(None)
}

/// Adjacent assistant items (reasoning, messages and function calls), which are one
/// assistant message in the chat format.
#[derive(Default)]
struct AssistantTurn {
    reasoning: String,
    text: String,
    calls: Vec<Value>,
    present: bool,
}

impl AssistantTurn {
    fn flush(&mut self, messages: &mut Vec<Value>) {
        let turn = std::mem::take(self);
        if !turn.present {
            return;
        }
        let content = if turn.text.is_empty() && !turn.calls.is_empty() {
            Value::Null
        } else {
            Value::String(turn.text)
        };
        let mut message = json!({"role":"assistant","content":content});
        if !turn.reasoning.is_empty() {
            message["reasoning_content"] = Value::String(turn.reasoning);
        }
        if !turn.calls.is_empty() {
            message["tool_calls"] = Value::Array(turn.calls);
        }
        messages.push(message);
    }
}

fn translate_item(item: &Value, turn: &mut AssistantTurn, messages: &mut Vec<Value>) -> Result<(), String> {
    let kind = match &item["type"] {
        Value::Null if !item["role"].is_null() => "message",
        Value::String(kind) => kind,
        _ => return Err("item needs a type or a role".into()),
    };
    match kind {
        "message" => match field(item, "role")? {
            "assistant" => {
                turn.text.push_str(&assistant_text(&item["content"])?);
                turn.present = true;
            }
            "system" | "developer" => {
                turn.flush(messages);
                messages.push(json!({"role":"system","content":system_content(&item["content"])?}));
            }
            "user" => {
                turn.flush(messages);
                messages.push(json!({"role":"user","content":content(&item["content"])?}));
            }
            role => return Err(format!("unsupported role {role:?}: expected system, developer, user or assistant")),
        },
        "reasoning" => {
            if let Some(reasoning) = reasoning_text(item)? {
                turn.reasoning.push_str(&reasoning);
                turn.present = true;
            }
        }
        "function_call" => {
            let arguments = match text(item, "arguments")? {
                "" => "{}",
                arguments => arguments,
            };
            turn.calls.push(json!({"id":field(item, "call_id")?,"type":"function",
                "function":{"name":field(item, "name")?,"arguments":arguments}}));
            turn.present = true;
        }
        "function_call_output" => {
            turn.flush(messages);
            let output = content(&item["output"]).map_err(|e| format!("invalid output: {e}"))?;
            messages.push(json!({"role":"tool","tool_call_id":field(item, "call_id")?,"content":output}));
        }
        kind => return Err(format!("unsupported item type {kind:?}")),
    }
    Ok(())
}

fn translate_input(input: &Value, messages: &mut Vec<Value>) -> Result<(), String> {
    match input {
        Value::String(_) => messages.push(json!({"role":"user","content":input})),
        Value::Array(items) => {
            let mut turn = AssistantTurn::default();
            for (i, item) in items.iter().enumerate() {
                translate_item(item, &mut turn, messages).map_err(|e| format!("input[{i}]: {e}"))?;
            }
            turn.flush(messages);
        }
        _ => return Err("input must be a string or an array of items".into()),
    }
    if !messages.iter().any(|m| m["role"] == "user" || m["role"] == "tool") {
        return Err("input must include a user message or a function_call_output".into());
    }
    Ok(())
}

/// Moves the flat Responses function fields under `function`, as in chat requests.
fn translate_tool(tool: &Value) -> Result<Value, String> {
    let kind = field(tool, "type")?;
    if kind != "function" {
        return Err(format!("unsupported tool type {kind:?}: only function tools are available"));
    }
    let mut function = json!({"name":field(tool, "name")?});
    for (key, valid, expected) in [
        ("description", tool["description"].is_string(), "a string"),
        ("parameters", tool["parameters"].is_object(), "an object"),
        ("strict", tool["strict"].is_boolean(), "a boolean"),
    ] {
        match &tool[key] {
            Value::Null => {}
            value if valid => function[key] = value.clone(),
            _ => return Err(format!("tool.{key} must be {expected}")),
        }
    }
    Ok(json!({"type":"function","function":function}))
}

fn translate_tool_choice(choice: &Value, tools: &mut Option<Vec<Value>>) -> Result<Value, String> {
    let declared = tools.as_deref().unwrap_or_default();
    match choice {
        Value::String(mode) => match mode.as_str() {
            "none" => *tools = None,
            "auto" => {}
            "required" if !declared.is_empty() => {}
            "required" => return Err("tool_choice \"required\" needs tools".into()),
            mode => return Err(format!("unsupported tool_choice {mode:?}")),
        },
        Value::Object(_) => {
            let kind = field(choice, "type")?;
            if kind != "function" {
                return Err(format!("unsupported tool_choice type {kind:?}"));
            }
            let name = field(choice, "name")?;
            if !declared.iter().any(|tool| tool["function"]["name"] == name) {
                return Err("tool_choice names an undeclared tool".into());
            }
            return Ok(json!({"type":"function","function":{"name":name}}));
        }
        _ => return Err("tool_choice must be a string or an object".into()),
    }
    Ok(choice.clone())
}

/// `text.format` holds the schema fields that chat requests nest under `json_schema`.
fn parse_format(format: &Value) -> Result<ResponseFormat, String> {
    let nested = match format {
        Value::Null => return Ok(ResponseFormat::Text),
        Value::Object(fields) if format["type"] == "json_schema" => {
            let spec: serde_json::Map<_, _> = fields
                .iter()
                .filter(|(key, value)| key.as_str() != "type" && !value.is_null())
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect();
            json!({"type":"json_schema","json_schema":spec})
        }
        _ => format.clone(),
    };
    ResponseFormat::parse(nested).map_err(|e| format!("invalid text.format: {e}"))
}

fn effort_name(effort: f32) -> Value {
    match effort {
        0.0 => json!("none"),
        0.1 => json!("minimal"),
        0.2 => json!("low"),
        0.7 => json!("medium"),
        0.9 => json!("high"),
        0.99 => json!("xhigh"),
        other => decimal(other),
    }
}

/// The shortest decimal of an `f32`: `0.7`, not `0.699999988079071`.
fn decimal(value: f32) -> Value {
    json!(value.to_string().parse::<f64>().unwrap_or(f64::from(value)))
}

pub(crate) fn parse_with_effort(
    body: &[u8],
    strict_text: bool,
    default_effort: f32,
    defaults: &crate::SamplingDefaults,
) -> Result<Parsed, String> {
    let req: Request = serde_json::from_slice(body).map_err(|e| e.to_string())?;
    if req.previous_response_id.is_some() || req.conversation.is_some() {
        return Err("previous_response_id and conversation are unavailable: BARE is stateless and stores no \
            responses, so pass the full conversation history in input"
            .into());
    }
    if req.background == Some(true) {
        return Err("background responses are unavailable: BARE is stateless and stores no responses".into());
    }
    let default_limit =
        if strict_text { crate::default_max_tokens() } else { crate::default_chat_max_tokens() };
    let max_tokens =
        crate::parse_token_limit(req.max_output_tokens.as_ref(), "max_output_tokens", default_limit)?;
    let sampling = crate::resolve_openai_sampling(
        defaults,
        req.temperature,
        req.top_p,
        req.top_k,
        req.min_p,
        req.presence_penalty,
        req.repetition_penalty,
    )?;

    // Explicit nulls mean "unset" in the SDKs.
    let mut extra = req.extra;
    extra.retain(|key, value| !value.is_null() && !IGNORED_OPTIONS.contains(&key.as_str()));
    // Obfuscation padding is optional for clients to receive.
    if extra
        .get("stream_options")
        .and_then(Value::as_object)
        .is_some_and(|options| options.keys().all(|key| key == "include_obfuscation"))
    {
        extra.remove("stream_options");
    }
    let mut unsupported: Vec<String> = extra.into_keys().collect();

    let reasoning = req.reasoning.unwrap_or_default();
    unsupported.extend(
        reasoning
            .iter()
            .filter(|(key, value)| {
                !value.is_null() && !matches!(key.as_str(), "effort" | "summary" | "generate_summary")
            })
            .map(|(key, _)| format!("reasoning.{key}")),
    );
    let native_effort = reasoning.get("effort").filter(|v| !v.is_null());
    let flat_effort = req.reasoning_effort.as_ref();
    if let (Some(native), Some(flat)) = (native_effort, flat_effort) {
        if crate::parse_effort(Some(native))? != crate::parse_effort(Some(flat))? {
            return Err(
                "conflicting thinking settings: reasoning.effort disagrees with reasoning_effort".into()
            );
        }
    }
    let thinking = crate::ChatTemplateKwargs::from_request(req.chat_template_kwargs, strict_text)?;
    let reasoning_effort =
        thinking.resolve(req.enable_thinking, native_effort.or(flat_effort), None, default_effort)?;

    let text_options = req.text.unwrap_or_default();
    unsupported.extend(
        text_options
            .iter()
            .filter(|(key, value)| {
                // "medium" is the default verbosity, so asking for it changes nothing.
                !value.is_null() && *key != "format" && !(*key == "verbosity" && *value == "medium")
            })
            .map(|(key, _)| format!("text.{key}")),
    );
    let format = text_options.get("format").filter(|v| !v.is_null());
    let response_format = parse_format(format.unwrap_or(&Value::Null))?;

    let wire_tools = req.tools.unwrap_or_default();
    let mut tools = Some(wire_tools.iter().map(translate_tool).collect::<Result<Vec<_>, _>>()?)
        .filter(|tools| !tools.is_empty());
    let tool_choice =
        req.tool_choice.as_ref().map(|choice| translate_tool_choice(choice, &mut tools)).transpose()?;
    let stop = crate::parse_stop_sequences(req.stop, true)?;
    if response_format.is_structured() && (!stop.is_empty() || tools.is_some()) {
        return Err("a structured text.format cannot be combined with stop sequences or tools; \
            set tool_choice to none when tools are present"
            .into());
    }

    let mut messages = Vec::new();
    if let Some(instructions) = req.instructions.as_ref().filter(|s| !s.is_empty()) {
        messages.push(json!({"role":"system","content":instructions}));
    }
    translate_input(&req.input, &mut messages)?;
    if strict_text && messages.last().is_some_and(|m| m["role"] == "assistant") {
        return Err("assistant prefill is unsupported on this backend; end with a user turn".into());
    }
    thinking.apply_to_history(&mut messages);
    let (_, prompt, image_urls) = crate::extract_chat_multimodal(&messages)?;
    let stream = req.stream.unwrap_or(false);

    let echo = json!({
        "instructions": req.instructions,
        "max_output_tokens": req.max_output_tokens,
        "metadata": req.metadata.unwrap_or_default(),
        "parallel_tool_calls": req.parallel_tool_calls.unwrap_or(true),
        "previous_response_id": null,
        "reasoning": {
            "effort": effort_name(reasoning_effort),
            "summary": reasoning.get("summary"),
        },
        "store": false,
        "temperature": decimal(sampling.temperature),
        "text": {"format": format.cloned().unwrap_or_else(|| json!({"type":"text"}))},
        "tool_choice": req.tool_choice.unwrap_or_else(|| json!("auto")),
        "tools": wire_tools,
        "top_p": decimal(sampling.top_p),
        "truncation": "disabled",
    });
    Ok(Parsed {
        params: GenerateParams {
            requested_model: req.model,
            prompt,
            prompt_ids: None,
            unsupported_options: unsupported,
            messages,
            tools,
            tool_choice,
            is_chat: true,
            max_tokens,
            temperature: sampling.temperature,
            top_p: sampling.top_p,
            top_k: sampling.top_k,
            min_p: sampling.min_p,
            presence_penalty: sampling.presence_penalty,
            repetition_penalty: sampling.repetition_penalty,
            seed: req.seed,
            stop,
            reasoning_effort,
            image_urls,
            response_format,
            refusal_guard: req.refusal_guard.unwrap_or(true),
            choice_index: 0,
            choice_count: 1,
            retain_prompt: true,
        },
        stream,
        echo,
    })
}

/// Restores the client's key order in tool schemas. Function-call arguments are
/// JSON strings on this route, so the messages already keep theirs.
pub(crate) fn wire_chat(body: &[u8], params: &GenerateParams) -> Result<WireChat, String> {
    let tools_json = params
        .tools
        .as_ref()
        .map(|tools| {
            let request: WireJson = serde_json::from_slice(body).map_err(|e| e.to_string())?;
            let declared = request.get("tools").ok_or("missing ordered tool declarations")?;
            if tools.len() != declared.items().len() {
                return Err(String::from("mismatched ordered tool declarations"));
            }
            let ordered = tools
                .iter()
                .zip(declared.items())
                .map(|(tool, wire)| {
                    let mut tool = WireJson::from_value(tool.clone());
                    if let Some(schema) =
                        tool.get_mut("function").and_then(|function| function.get_mut("parameters"))
                    {
                        *schema = wire.get("parameters").ok_or("missing ordered tool schema")?.clone();
                    }
                    Ok(tool)
                })
                .collect::<Result<_, String>>()?;
            Ok(WireJson::Array(ordered).json())
        })
        .transpose()?;
    // Serialize the borrowed values directly. Building an owned Array first deep-clones
    // every message (and can duplicate large histories) before serialization.
    let messages_json = serde_json::to_string(&params.messages).map_err(|e| e.to_string())?;
    Ok(WireChat { messages_json, tools_json })
}

#[derive(PartialEq, Eq, Clone, Copy)]
enum Kind {
    Reasoning,
    Message,
    Call,
}

/// One entry of the response's `output` array.
struct Item {
    kind: Kind,
    id: String,
    /// Reasoning or message text, or the arguments of a call.
    text: String,
    call_id: String,
    name: String,
}

impl Item {
    fn part(&self, text: &str) -> Value {
        match self.kind {
            Kind::Reasoning => json!({"type":"reasoning_text","text":text}),
            _ => json!({"type":"output_text","text":text,"annotations":[]}),
        }
    }

    /// The item as announced by `response.output_item.added`, before any content.
    fn started(&self) -> Value {
        match self.kind {
            Kind::Reasoning => {
                json!({"id":self.id,"type":"reasoning","status":"in_progress","summary":[],"content":[]})
            }
            Kind::Message => {
                json!({"id":self.id,"type":"message","status":"in_progress","role":"assistant","content":[]})
            }
            Kind::Call => json!({"id":self.id,"type":"function_call","status":"in_progress",
                "call_id":self.call_id,"name":self.name,"arguments":""}),
        }
    }

    fn finished(&self, status: &str) -> Value {
        let mut item = self.started();
        item["status"] = json!(status);
        if self.kind == Kind::Call {
            item["arguments"] = json!(self.text);
        } else {
            item["content"] = json!([self.part(&self.text)]);
        }
        item
    }
}

/// Process-unique hex for response, message and item IDs. Clients replay `call_id`s from many
/// responses in one history, so they must not repeat, not even across a restart.
pub(crate) fn next_id() -> String {
    static STARTED: OnceLock<u64> = OnceLock::new();
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let started = STARTED.get_or_init(|| {
        SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |elapsed| elapsed.as_nanos() as u64)
    });
    format!("{started:016x}{:08x}", NEXT.fetch_add(1, Ordering::Relaxed))
}

struct Response<'a> {
    id: String,
    created_at: u64,
    model: ModelEcho<'a>,
    echo: &'a Value,
    thinking: bool,
    items: Vec<Item>,
    /// Live count, for a backend whose final stats lack one.
    reasoning_tokens: usize,
}

impl<'a> Response<'a> {
    fn new(model: ModelEcho<'a>, thinking: bool, echo: &'a Value) -> Self {
        Self {
            id: next_id(),
            created_at: SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |elapsed| elapsed.as_secs()),
            model,
            echo,
            thinking,
            items: Vec::new(),
            reasoning_tokens: 0,
        }
    }

    /// The item kind, text and tool name carried by an event, if it is client-visible.
    fn visible(&mut self, event: StreamEvent) -> Option<(Kind, String, String)> {
        match event {
            StreamEvent::ReasoningTokens(count) => {
                self.reasoning_tokens = count;
                None
            }
            StreamEvent::Reasoning(text) if self.thinking && !text.is_empty() => {
                Some((Kind::Reasoning, text, String::new()))
            }
            StreamEvent::Content(text) if !text.is_empty() => Some((Kind::Message, text, String::new())),
            StreamEvent::ToolCall { name, arguments, .. } => Some((Kind::Call, arguments, name)),
            _ => None,
        }
    }

    /// Whether text of this kind continues the last item instead of starting one.
    fn continues(&self, kind: Kind) -> bool {
        kind != Kind::Call && self.items.last().is_some_and(|item| item.kind == kind)
    }

    fn start(&mut self, kind: Kind, text: String, name: String) {
        let index = self.items.len();
        let prefix = match kind {
            Kind::Reasoning => "rs",
            Kind::Message => "msg",
            Kind::Call => "fc",
        };
        self.items.push(Item {
            kind,
            id: format!("{prefix}_{}_{index}", self.id),
            text,
            call_id: format!("call_{}_{index}", self.id),
            name,
        });
    }

    /// Only the item cut off by the token limit is incomplete.
    fn item_status(&self, index: usize, status: &'static str) -> &'static str {
        if index + 1 == self.items.len() && self.items[index].kind != Kind::Call {
            status
        } else {
            "completed"
        }
    }

    fn output(&self, status: &'static str) -> Vec<Value> {
        self.items
            .iter()
            .enumerate()
            .map(|(index, item)| item.finished(self.item_status(index, status)))
            .collect()
    }

    fn json(&self, status: &str, output: Vec<Value>, usage: Value) -> Value {
        let mut response = self.echo.clone();
        response["id"] = json!(format!("resp_{}", self.id));
        response["object"] = json!("response");
        response["created_at"] = json!(self.created_at);
        response["status"] = json!(status);
        response["error"] = Value::Null;
        response["incomplete_details"] =
            if status == "incomplete" { json!({"reason":"max_output_tokens"}) } else { Value::Null };
        response["model"] = json!(self.model.get());
        response["output"] = Value::Array(output);
        response["usage"] = usage;
        response
    }

    fn usage(&self, stats: &GenerateStats, energy: Option<&DecodeGpuEnergy>) -> Value {
        let mut usage = json!({
            "input_tokens": stats.prompt_tokens,
            "input_tokens_details": {"cached_tokens": stats.cached_tokens},
            "output_tokens": stats.completion_tokens,
            "output_tokens_details": {
                "reasoning_tokens": stats.reasoning_tokens.unwrap_or(self.reasoning_tokens),
            },
            "total_tokens": stats.prompt_tokens + stats.completion_tokens,
        });
        crate::add_generation_metrics(&mut usage, stats, energy);
        usage
    }
}

fn status(stats: &GenerateStats) -> &'static str {
    if stats.finish_reason == "length" {
        "incomplete"
    } else {
        "completed"
    }
}

/// Numbered `event:`/`data:` records. Each method returns false once the client is gone.
#[derive(Default)]
struct Events {
    sequence: u64,
}

impl Events {
    fn send(&mut self, stream: &mut TcpStream, name: &str, mut value: Value) -> bool {
        value["type"] = json!(name);
        value["sequence_number"] = json!(self.sequence);
        self.sequence += 1;
        write!(stream, "event: {name}\ndata: {value}\n\n").and_then(|_| stream.flush()).is_ok()
    }

    fn begin(&mut self, stream: &mut TcpStream, response: &Response<'_>) -> bool {
        let snapshot = json!({"response": response.json("in_progress", Vec::new(), Value::Null)});
        self.send(stream, "response.created", snapshot.clone())
            && self.send(stream, "response.in_progress", snapshot)
    }

    /// Announces the last item, with its content part if it has one.
    fn open(&mut self, stream: &mut TcpStream, response: &Response<'_>) -> bool {
        let index = response.items.len() - 1;
        let item = &response.items[index];
        self.send(stream, "response.output_item.added", json!({"output_index":index,"item":item.started()}))
            && (item.kind == Kind::Call
                || self.send(
                    stream,
                    "response.content_part.added",
                    json!({"item_id":item.id,"output_index":index,"content_index":0,"part":item.part("")}),
                ))
    }

    fn delta(&mut self, stream: &mut TcpStream, response: &Response<'_>, delta: &str) -> bool {
        let index = response.items.len() - 1;
        let item = &response.items[index];
        let mut value = json!({"item_id":item.id,"output_index":index,"delta":delta});
        let name = match item.kind {
            Kind::Reasoning => "response.reasoning_text.delta",
            Kind::Message => {
                value["logprobs"] = json!([]);
                "response.output_text.delta"
            }
            Kind::Call => "response.function_call_arguments.delta",
        };
        if item.kind != Kind::Call {
            value["content_index"] = json!(0);
        }
        self.send(stream, name, value)
    }

    /// Finishes the last item.
    fn close(&mut self, stream: &mut TcpStream, response: &Response<'_>, status: &'static str) -> bool {
        let index = response.items.len() - 1;
        let item = &response.items[index];
        let content = if item.kind == Kind::Call {
            self.send(
                stream,
                "response.function_call_arguments.done",
                json!({"item_id":item.id,"output_index":index,"name":item.name,"arguments":item.text}),
            )
        } else {
            let mut done =
                json!({"item_id":item.id,"output_index":index,"content_index":0,"text":item.text});
            let name = if item.kind == Kind::Message {
                done["logprobs"] = json!([]);
                "response.output_text.done"
            } else {
                "response.reasoning_text.done"
            };
            self.send(stream, name, done)
                && self.send(
                    stream,
                    "response.content_part.done",
                    json!({"item_id":item.id,"output_index":index,"content_index":0,
                        "part":item.part(&item.text)}),
                )
        };
        content
            && self.send(
                stream,
                "response.output_item.done",
                json!({"output_index":index,"item":item.finished(response.item_status(index, status))}),
            )
    }

    /// Streams one visible event. Calls arrive whole, so they open and close at once.
    fn push(
        &mut self,
        stream: &mut TcpStream,
        response: &mut Response<'_>,
        (kind, text, name): (Kind, String, String),
    ) -> bool {
        if response.continues(kind) {
            let sent = self.delta(stream, response, &text);
            if let Some(item) = response.items.last_mut() {
                item.text.push_str(&text);
            }
            return sent;
        }
        let open = response.items.last().is_some_and(|item| item.kind != Kind::Call);
        if open && !self.close(stream, response, "completed") {
            return false;
        }
        response.start(kind, text.clone(), name);
        self.open(stream, response)
            && self.delta(stream, response, &text)
            && (kind != Kind::Call || self.close(stream, response, "completed"))
    }

    fn fail(&mut self, stream: &mut TcpStream, response: &Response<'_>, error: &str) {
        let (code, message) = if crate::is_model_not_found(error) {
            ("model_not_found", crate::model_not_found_message(error))
        } else {
            ("server_error", error)
        };
        let mut failed = response.json("failed", response.output("incomplete"), Value::Null);
        failed["error"] = json!({"code":code,"message":message});
        if self.send(stream, "response.failed", json!({"response":failed})) {
            self.send(stream, "error", json!({"code":code,"message":message,"param":null}));
        }
    }
}

pub(crate) fn generate(
    stream: &mut TcpStream,
    model: ModelEcho<'_>,
    thinking: bool,
    streaming: bool,
    events: crate::scheduler::ResponseEvents<'_>,
    echo: &Value,
    timing: &crate::RequestTiming,
) {
    let mut response = Response::new(model, thinking, echo);
    if !streaming {
        let result = events.choice(stream, |_, event| {
            if let Some((kind, text, name)) = response.visible(event) {
                if response.continues(kind) {
                    if let Some(item) = response.items.last_mut() {
                        item.text.push_str(&text);
                    }
                } else {
                    response.start(kind, text, name);
                }
            }
            true
        });
        match result {
            Ok((stats, energy)) => {
                timing.set_header();
                if response.items.is_empty() {
                    response.start(Kind::Message, String::new(), String::new());
                }
                let status = status(&stats);
                let usage = response.usage(&stats, energy.as_ref());
                let body = response.json(status, response.output(status), usage);
                crate::write_json_response(stream, "200 OK", &body.to_string());
            }
            Err(e) if crate::is_model_not_found(&e) => {
                crate::write_model_not_found(stream, crate::Protocol::Responses, &e)
            }
            Err(e) => crate::write_openai_error(stream, "500 Internal Server Error", "server_error", &e),
        }
        return;
    }

    let headers = format!("HTTP/1.1 200 OK\r\n{}Content-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n", crate::cors_headers());
    if stream.write_all(headers.as_bytes()).and_then(|_| stream.flush()).is_err() {
        return;
    }
    let mut sse = Events::default();
    let mut started = false;
    let mut aborted = false;
    let result = events.choice(stream, |stream, event| {
        // The worker has resolved this request's model by its first event.
        let begun = started || sse.begin(stream, &response);
        started = true;
        aborted = !begun
            || response.visible(event).is_some_and(|visible| !sse.push(stream, &mut response, visible));
        !aborted
    });
    if aborted || (!started && !sse.begin(stream, &response)) {
        return;
    }
    let (stats, energy) = match result {
        Ok(finished) => finished,
        Err(e) => return sse.fail(stream, &response, &e),
    };
    if response.items.is_empty() {
        response.start(Kind::Message, String::new(), String::new());
        if !sse.open(stream, &response) {
            return;
        }
    }
    let status = status(&stats);
    let open = response.items.last().is_some_and(|item| item.kind != Kind::Call);
    if open && !sse.close(stream, &response, status) {
        return;
    }
    let usage = response.usage(&stats, energy.as_ref());
    let body = response.json(status, response.output(status), usage);
    sse.send(stream, &format!("response.{status}"), json!({"response":body}));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{exchange, lora, sse_payloads, StrictSingle};
    use crate::{serve_connections, InferenceBackend, SamplingDefaults, ServeConfig};
    use std::io::Read;
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    type Seen = Arc<Mutex<Vec<(GenerateParams, Option<WireChat>)>>>;

    /// Plays back `events` and records what reached the backend.
    #[derive(Default)]
    struct Script {
        events: Vec<StreamEvent>,
        finish: &'static str,
        error: Option<&'static str>,
        ordered: bool,
        text_only: bool,
        seen: Seen,
    }

    impl InferenceBackend for Script {
        fn model_id(&self) -> &str {
            "fixture"
        }
        fn uses_ordered_chat(&self) -> bool {
            self.ordered
        }
        fn multimodal_rejection(&self) -> Option<&'static str> {
            self.text_only.then_some("this backend is text-only")
        }
        fn validate_response_format(format: &ResponseFormat) -> Result<(), String> {
            match format {
                ResponseFormat::JsonSchema(schema) if schema["type"] != "object" => {
                    Err("expected an object schema".into())
                }
                _ => Ok(()),
            }
        }
        fn generate_wire_stream(
            &mut self,
            params: &GenerateParams,
            wire: Option<&WireChat>,
            on_event: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            let result = self.generate_stream(params, on_event);
            self.seen.lock().unwrap().last_mut().unwrap().1 = wire.cloned();
            result
        }
        fn generate_stream(
            &mut self,
            params: &GenerateParams,
            on_event: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            self.seen.lock().unwrap().push((params.clone(), None));
            for event in self.events.clone() {
                on_event(event);
            }
            if let Some(error) = self.error {
                return Err(error.into());
            }
            Ok(GenerateStats {
                prompt_tokens: 17,
                cached_tokens: 11,
                completion_tokens: 6,
                reasoning_tokens: Some(2),
                ttft_ms: Some(1.5),
                finish_reason: self.finish.into(),
                ..Default::default()
            })
        }
    }

    fn call(name: &str, arguments: &str) -> StreamEvent {
        StreamEvent::ToolCall { index: 0, id: "call_0".into(), name: name.into(), arguments: arguments.into() }
    }

    fn agent_events() -> Vec<StreamEvent> {
        vec![
            StreamEvent::Start { prompt_tokens: 17, cached_tokens: 11 },
            StreamEvent::ReasoningTokens(1),
            StreamEvent::Reasoning("check".into()),
            StreamEvent::Reasoning("ing".into()),
            StreamEvent::Content("Let me ".into()),
            StreamEvent::Content("look.".into()),
            call("lookup", r#"{"city":"Oslo"}"#),
            call("lookup", r#"{"city":"Bergen"}"#),
        ]
    }

    fn parse(body: &Value) -> Result<Parsed, String> {
        parse_with_effort(body.to_string().as_bytes(), false, 0.9, &SamplingDefaults::default())
    }

    fn params(body: Value) -> GenerateParams {
        parse(&body).unwrap_or_else(|e| panic!("{body}: {e}")).params
    }

    fn rejected(body: Value) -> String {
        parse(&body).err().unwrap_or_else(|| panic!("accepted {body}"))
    }

    fn post(backend: Script, body: &Value) -> (String, Value) {
        let (status, body) = exchange(backend, "POST", "/v1/responses", &body.to_string());
        (status, serde_json::from_str(&body).unwrap())
    }

    /// Checks the framing shared by every event and returns the payloads.
    fn events(sse: &str) -> Vec<Value> {
        sse.trim_end()
            .split("\n\n")
            .enumerate()
            .map(|(i, record)| {
                let (name, data) = record.split_once("\ndata: ").unwrap();
                let payload: Value = serde_json::from_str(data).unwrap();
                assert_eq!(payload["type"], name.strip_prefix("event: ").unwrap());
                assert_eq!(payload["sequence_number"], i, "{record}");
                payload
            })
            .collect()
    }

    fn stream(backend: Script, mut body: Value) -> Vec<Value> {
        body["stream"] = json!(true);
        let (status, sse) = exchange(backend, "POST", "/v1/responses", &body.to_string());
        assert_eq!(status, "HTTP/1.1 200 OK", "{sse}");
        events(&sse)
    }

    fn names(events: &[Value]) -> Vec<&str> {
        events.iter().map(|e| e["type"].as_str().unwrap()).collect()
    }

    fn weather_tool() -> Value {
        json!({"type":"function","name":"lookup","description":"Weather","strict":true,
            "parameters":{"type":"object","properties":{"city":{"type":"string"}}}})
    }

    #[test]
    fn a_complete_response_has_every_output_item_and_setting() {
        let seen = Seen::default();
        let backend = Script { events: agent_events(), finish: "tool_calls", seen: seen.clone(), ..Default::default() };
        let (status, mut body) = post(
            backend,
            &json!({"model":"fixture","instructions":"Be brief.","input":"Weather?","max_output_tokens":99,
                "temperature":0.7,"top_p":0.9,"tools":[weather_tool()],"tool_choice":"required",
                "reasoning":{"effort":"low","summary":"auto"},"parallel_tool_calls":false,
                "metadata":{"k":"v"},"store":true,"truncation":"auto"}),
        );
        assert_eq!(status, "HTTP/1.1 200 OK", "{body}");
        // A host with an NVML GPU also reports live energy readings.
        body["usage"].as_object_mut().unwrap().retain(|key, _| !key.contains("gpu"));
        assert!(body["id"].as_str().unwrap().strip_prefix("resp_").unwrap().bytes().all(|b| b.is_ascii_hexdigit()));
        assert!(body["created_at"].as_u64().unwrap() > 1_700_000_000);
        for (key, expected) in [
            ("object", json!("response")),
            ("status", json!("completed")),
            ("error", Value::Null),
            ("incomplete_details", Value::Null),
            ("instructions", json!("Be brief.")),
            ("max_output_tokens", json!(99)),
            ("model", json!("fixture")),
            ("parallel_tool_calls", json!(false)),
            ("previous_response_id", Value::Null),
            ("reasoning", json!({"effort":"low","summary":"auto"})),
            ("store", json!(false)),
            ("temperature", json!(0.7)),
            ("text", json!({"format":{"type":"text"}})),
            ("tool_choice", json!("required")),
            ("tools", json!([weather_tool()])),
            ("top_p", json!(0.9)),
            ("truncation", json!("disabled")),
            ("metadata", json!({"k":"v"})),
            ("usage", json!({"input_tokens":17,"input_tokens_details":{"cached_tokens":11},"output_tokens":6,
                "output_tokens_details":{"reasoning_tokens":2},"total_tokens":23,"ttft_ms":1.5})),
        ] {
            assert_eq!(body.get(key), Some(&expected), "{key}");
        }
        assert!(body.get("output_text").is_none());
        let output = body["output"].as_array().unwrap();
        assert_eq!(output.len(), 4);
        assert_eq!(output[0]["type"], "reasoning");
        assert_eq!(output[0]["content"], json!([{"type":"reasoning_text","text":"checking"}]));
        assert_eq!(output[0]["summary"], json!([]));
        assert_eq!((&output[1]["type"], &output[1]["role"]), (&json!("message"), &json!("assistant")));
        assert_eq!(output[1]["content"], json!([{"type":"output_text","text":"Let me look.","annotations":[]}]));
        for (item, arguments) in output[2..].iter().zip([r#"{"city":"Oslo"}"#, r#"{"city":"Bergen"}"#]) {
            assert_eq!((&item["type"], &item["name"]), (&json!("function_call"), &json!("lookup")));
            assert_eq!(item["arguments"], arguments);
            assert!(item["id"].as_str().unwrap().starts_with("fc_"));
            assert!(item["call_id"].as_str().unwrap().starts_with("call_"));
        }
        assert_ne!(output[2]["call_id"], output[3]["call_id"]);
        assert!(output.iter().all(|item| item["status"] == "completed"));

        let seen = &seen.lock().unwrap()[0].0;
        assert_eq!((seen.max_tokens, seen.temperature, seen.top_p, seen.reasoning_effort), (99, 0.7, 0.9, 0.2));
        assert_eq!(seen.tool_choice, Some(json!("required")));
        assert!(seen.unsupported_options.is_empty() && seen.is_chat);
        assert_eq!(seen.tools.as_ref().unwrap()[0], json!({"type":"function","function":{
            "name":"lookup","description":"Weather","strict":true,
            "parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}));
        assert_eq!(seen.messages, [json!({"role":"system","content":"Be brief."}), json!({"role":"user","content":"Weather?"})]);
    }

    #[test]
    fn length_limits_and_empty_outputs_are_reported() {
        let cut = || Script {
            events: vec![StreamEvent::Reasoning("a".into()), StreamEvent::Content("b".into())],
            finish: "length",
            ..Default::default()
        };
        let (_, body) = post(cut(), &json!({"input":"hi"}));
        assert_eq!(body["status"], "incomplete");
        assert_eq!(body["incomplete_details"], json!({"reason":"max_output_tokens"}));
        assert_eq!(body["output"][0]["status"], "completed");
        assert_eq!(body["output"][1]["status"], "incomplete");
        let streamed = stream(cut(), json!({"input":"hi"}));
        let last = streamed.last().unwrap();
        assert_eq!(last["type"], "response.incomplete");
        assert_eq!(last["response"]["incomplete_details"]["reason"], "max_output_tokens");
        assert_eq!(last["response"]["output"][1]["status"], "incomplete");

        // Reasoning is hidden when thinking is off; an empty reply still has a message.
        let quiet = || Script { events: vec![StreamEvent::Reasoning("a".into())], finish: "stop", ..Default::default() };
        let request = json!({"input":"hi","reasoning":{"effort":"none"}});
        let (_, body) = post(quiet(), &request);
        assert_eq!(body["output"].as_array().unwrap().len(), 1);
        assert_eq!(body["output"][0]["content"][0]["text"], "");
        let streamed = stream(quiet(), request);
        assert_eq!(
            names(&streamed),
            [
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.completed",
            ]
        );
        // Reasoning alone needs no filler message.
        let (_, body) = post(quiet(), &json!({"input":"hi"}));
        assert_eq!(body["output"].as_array().unwrap().len(), 1);
        assert_eq!(body["output"][0]["type"], "reasoning");
    }

    #[test]
    fn streams_the_documented_event_sequence() {
        let backend = Script { events: agent_events(), finish: "tool_calls", ..Default::default() };
        let events = stream(backend, json!({"input":"Weather?","tools":[weather_tool()]}));
        let call = [
            "response.output_item.added",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
            "response.output_item.done",
        ];
        let mut expected = vec![
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.content_part.added",
            "response.reasoning_text.delta",
            "response.reasoning_text.delta",
            "response.reasoning_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
        ];
        expected.extend(call);
        expected.extend(call);
        expected.push("response.completed");
        assert_eq!(names(&events), expected);

        for event in &events[..2] {
            assert_eq!(event["response"]["status"], "in_progress");
            assert_eq!(event["response"]["output"], json!([]));
            assert_eq!(event["response"].get("usage"), Some(&Value::Null));
        }
        assert_eq!(events[3]["part"], json!({"type":"reasoning_text","text":""}));
        assert_eq!(events[10]["part"], json!({"type":"output_text","text":"","annotations":[]}));
        assert_eq!((&events[11]["delta"], &events[12]["delta"]), (&json!("Let me "), &json!("look.")));
        assert_eq!(events[13]["text"], "Let me look.");
        assert_eq!(events[16]["item"]["arguments"], "");
        assert_eq!(events[17]["delta"], r#"{"city":"Oslo"}"#);
        assert_eq!(events[18]["arguments"], r#"{"city":"Oslo"}"#);

        // Every event names its item, and the finished items are the final output.
        let done = events.last().unwrap();
        let output = done["response"]["output"].as_array().unwrap();
        assert_eq!(done["response"]["status"], "completed");
        assert_eq!(done["response"]["id"], events[0]["response"]["id"]);
        assert_eq!(done["response"]["usage"]["total_tokens"], 23);
        assert_eq!(output.len(), 4);
        for event in &events[2..events.len() - 1] {
            let item = &output[event["output_index"].as_u64().unwrap() as usize];
            let id = event.get("item_id").unwrap_or(&event["item"]["id"]);
            assert_eq!(*id, item["id"], "{event}");
            if event["type"] == "response.output_item.done" {
                assert_eq!(event["item"], *item);
            }
        }
    }

    #[test]
    fn backend_errors_use_openai_errors_before_and_during_a_stream() {
        let failing = || Script {
            events: vec![StreamEvent::Content("par".into())],
            error: Some("device lost"),
            ..Default::default()
        };
        let (status, body) = post(failing(), &json!({"input":"hi"}));
        assert_eq!(status, "HTTP/1.1 500 Internal Server Error");
        assert_eq!(body, json!({"error":{"type":"server_error","message":"device lost"}}));

        for (events, count) in [(vec![StreamEvent::Content("par".into())], 7), (Vec::new(), 4)] {
            let events = stream(Script { events, ..failing() }, json!({"input":"hi"}));
            assert_eq!(events.len(), count, "{events:?}");
            let failed = &events[count - 2];
            assert_eq!(failed["type"], "response.failed");
            assert_eq!(failed["response"]["status"], "failed");
            assert_eq!(failed["response"]["error"], json!({"code":"server_error","message":"device lost"}));
            let error = &events[count - 1];
            assert_eq!((&error["type"], &error["message"]), (&json!("error"), &json!("device lost")));
        }
    }

    #[test]
    fn multi_turn_items_become_chat_messages() {
        let request = json!({
            "instructions":"Use tools.",
            "input":[
                {"role":"developer","content":[{"type":"input_text","text":"Be terse."}]},
                {"type":"message","role":"user","content":[
                    {"type":"input_text","text":"Compare"},
                    {"type":"input_image","image_url":"data:image/png;base64,AA==","detail":"auto"},
                    {"type":"image_url","image_url":{"url":"https://example.com/a.png"}}
                ]},
                {"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"brief"}],
                    "content":[{"type":"reasoning_text","text":"I need "},{"type":"reasoning_text","text":"both."}]},
                {"type":"message","id":"msg_1","status":"completed","role":"assistant",
                    "content":[{"type":"output_text","text":"Looking.","annotations":[]}]},
                {"type":"function_call","id":"fc_1","call_id":"c1","name":"lookup","arguments":"{\"city\":\"Oslo\"}"},
                {"type":"function_call","call_id":"c2","name":"now","arguments":""},
                {"type":"function_call_output","call_id":"c1","output":"4C"},
                {"type":"function_call_output","call_id":"c2","output":[
                    {"type":"input_text","text":"noon"},{"type":"input_image","image_url":"https://example.com/b.png"}
                ]},
                {"type":"reasoning","summary":[],"encrypted_content":"opaque"},
                {"type":"reasoning","summary":[{"type":"summary_text","text":"one"},{"type":"summary_text","text":"two"}]},
                {"role":"assistant","content":[{"type":"refusal","refusal":"No."}]},
                {"type":"reasoning","summary":[],"encrypted_content":"opaque"},
                {"role":"user","content":"Go on."}
            ]
        });
        let parsed = params(request.clone());
        assert_eq!(
            Value::Array(parsed.messages),
            json!([
                {"role":"system","content":"Use tools."},
                {"role":"system","content":[{"type":"text","text":"Be terse."}]},
                {"role":"user","content":[
                    {"type":"text","text":"Compare"},
                    {"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}},
                    {"type":"image_url","image_url":{"url":"https://example.com/a.png"}}
                ]},
                {"role":"assistant","content":"Looking.","reasoning_content":"I need both.","tool_calls":[
                    {"id":"c1","type":"function","function":{"name":"lookup","arguments":"{\"city\":\"Oslo\"}"}},
                    {"id":"c2","type":"function","function":{"name":"now","arguments":"{}"}}
                ]},
                {"role":"tool","tool_call_id":"c1","content":"4C"},
                {"role":"tool","tool_call_id":"c2","content":[
                    {"type":"text","text":"noon"},{"type":"image_url","image_url":{"url":"https://example.com/b.png"}}
                ]},
                {"role":"assistant","content":"No.","reasoning_content":"one\n\ntwo"},
                {"role":"user","content":"Go on."}
            ])
        );
        assert_eq!(parsed.prompt, "Go on.");
        assert_eq!(parsed.image_urls.len(), 3);

        let mut request = request;
        request["chat_template_kwargs"] = json!({"preserve_thinking":false});
        assert!(params(request).messages.iter().all(|m| m.get("reasoning_content").is_none()));

        // A call with no text has null content, as in chat history.
        let calls = params(json!({"input":[{"role":"user","content":"x"},
            {"type":"function_call","call_id":"c","name":"f","arguments":"{}"},
            {"type":"function_call_output","call_id":"c","output":"ok"}]}));
        assert_eq!(calls.messages[1].get("content"), Some(&Value::Null));
    }

    #[test]
    fn a_response_can_be_replayed_as_input() {
        let (_, body) = post(
            Script { events: agent_events(), finish: "tool_calls", ..Default::default() },
            &json!({"input":"Weather?"}),
        );
        let mut input = vec![json!({"role":"user","content":"Weather?"})];
        input.extend(body["output"].as_array().unwrap().iter().cloned());
        for item in &body["output"].as_array().unwrap()[2..] {
            input.push(json!({"type":"function_call_output","call_id":item["call_id"],"output":"4C"}));
        }
        let messages = params(json!({"input":input})).messages;
        assert_eq!(messages.len(), 4);
        assert_eq!(messages[1]["reasoning_content"], "checking");
        assert_eq!(messages[1]["content"], "Let me look.");
        for i in 0..2 {
            assert_eq!(messages[1]["tool_calls"][i]["id"], messages[2 + i]["tool_call_id"]);
        }
    }

    #[test]
    fn invalid_requests_are_rejected() {
        for (body, message) in [
            (json!({}), "input"),
            (json!({"input":null}), "input must be"),
            (json!({"input":[]}), "must include a user message"),
            (json!({"input":[{"role":"system","content":"x"}]}), "must include a user message"),
            (json!({"input":[{"type":"item_reference","id":"msg_1"}]}), "input[0]: unsupported item type"),
            (json!({"input":[{"type":"web_search_call"}]}), "unsupported item type"),
            (json!({"input":[{"content":"x"}]}), "type or a role"),
            (json!({"input":[{"role":"tool","content":"x"}]}), "unsupported role"),
            (json!({"input":[{"role":"user"}]}), "content must be"),
            (json!({"input":[{"role":"user","content":[{"type":"input_file","file_id":"f"}]}]}), "input_file"),
            (json!({"input":[{"role":"user","content":[{"type":"input_image","file_id":"f"}]}]}), "image_url"),
            (json!({"input":[{"role":"system","content":[{"type":"input_image","image_url":"u"}]}]}), "must be text"),
            (json!({"input":[{"type":"function_call","name":"f","arguments":"{}"}]}), "call_id"),
            (json!({"input":[{"type":"function_call_output","call_id":"c"}]}), "output"),
            (json!({"input":"x","max_output_tokens":0}), "max_output_tokens must be a positive integer"),
            (json!({"input":"x","max_output_tokens":"9"}), "max_output_tokens must be a positive integer"),
            (json!({"input":"x","temperature":2.5}), "temperature"),
            (json!({"input":"x","top_k":-2}), "top_k"),
            (json!({"input":"x","stop":5}), "stop string"),
            (json!({"input":"x","previous_response_id":"resp_1"}), "stateless"),
            (json!({"input":"x","conversation":"conv_1"}), "stateless"),
            (json!({"input":"x","background":true}), "background"),
            (json!({"input":"x","reasoning":{"effort":"huge"}}), "reasoning_effort"),
            (json!({"input":"x","reasoning":{"effort":"low"},"reasoning_effort":"high"}), "conflicting"),
            (json!({"input":"x","reasoning":{"effort":"low"},"enable_thinking":false}), "conflicting"),
            (json!({"input":"x","tools":[{"type":"web_search_preview"}]}), "unsupported tool type"),
            (json!({"input":"x","tools":[{"type":"file_search"}]}), "unsupported tool type"),
            (json!({"input":"x","tools":[{"type":"code_interpreter"}]}), "unsupported tool type"),
            (json!({"input":"x","tools":[{"type":"function"}]}), "name"),
            (json!({"input":"x","tools":[{"type":"function","name":"f","parameters":[]}]}), "parameters"),
            (json!({"input":"x","tool_choice":"required"}), "needs tools"),
            (json!({"input":"x","tools":[],"tool_choice":"required"}), "needs tools"),
            (json!({"input":"x","tool_choice":"any"}), "unsupported tool_choice"),
            (json!({"input":"x","tools":[weather_tool()],"tool_choice":{"type":"function","name":"other"}}), "undeclared"),
            (json!({"input":"x","text":{"format":{"type":"json_schema","schema":{}}}}), "text.format"),
            (json!({"input":"x","text":{"format":{"type":"grammar"}}}), "text.format"),
            (json!({"input":"x","text":{"format":{"type":"json_object"}},"stop":"}"}), "cannot be combined"),
            (json!({"input":"x","text":{"format":{"type":"json_object"}},"tools":[weather_tool()]}), "cannot be combined"),
        ] {
            let error = rejected(body.clone());
            assert!(error.contains(message), "{body}: {error}");
        }
        let (status, body) = post(Script::default(), &json!({"input":"x","previous_response_id":"resp_1"}));
        assert_eq!(status, "HTTP/1.1 400 Bad Request");
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert!(body["error"]["message"].as_str().unwrap().contains("full conversation history in input"));
    }

    #[test]
    fn optional_settings_resolve_like_chat() {
        // Explicit nulls and stateless SDK fields are the same as leaving them out.
        let quiet = params(json!({"input":"x","model":null,"stream":null,"max_output_tokens":null,
            "previous_response_id":null,"conversation":null,"background":false,"text":null,"reasoning":null,"tools":null,
            "tool_choice":null,"stop":null,"prompt":null,"store":true,"truncation":"auto","metadata":{},"user":"u",
            "parallel_tool_calls":true,"include":["reasoning.encrypted_content"],"service_tier":"auto",
            "prompt_cache_key":"k","safety_identifier":"s","max_tool_calls":3,"stream_options":{"include_obfuscation":false}}));
        assert_eq!(quiet.unsupported_options, Vec::<String>::new());
        assert_eq!((quiet.max_tokens, quiet.reasoning_effort, quiet.temperature), (32_768, 0.9, 0.0));
        assert!(quiet.refusal_guard && quiet.tools.is_none());
        let odd = params(json!({"input":"x","top_logprobs":3,"text":{"verbosity":"low"},"reasoning":{"mode":"pro"},
            "seed":7,"stop":["a","b"],"refusal_guard":false}));
        assert_eq!(odd.unsupported_options, ["top_logprobs", "reasoning.mode", "text.verbosity"]);
        assert_eq!((odd.seed, odd.stop.len(), odd.refusal_guard), (Some(7), 2, false));

        let defaults = SamplingDefaults { temperature: Some(0.6), top_k: Some(20), ..Default::default() };
        let parse = |body: Value, strict| {
            parse_with_effort(body.to_string().as_bytes(), strict, 0.7, &defaults)
        };
        let parsed = parse(json!({"input":"x","top_k":0}), true).ok().unwrap();
        assert_eq!((parsed.params.max_tokens, parsed.params.reasoning_effort), (512, 0.7));
        assert_eq!((parsed.params.temperature, parsed.params.top_k), (0.6, 0));
        assert_eq!(parsed.echo["temperature"], 0.6);
        assert_eq!(parsed.echo["reasoning"]["effort"], "medium");
        assert!(parse(json!({"input":"x","chat_template_kwargs":{"preserve_thinking":false}}), true).is_err());
        let prefill = json!({"input":[{"role":"user","content":"x"},{"role":"assistant","content":"y"}]});
        assert!(parse(prefill.clone(), true).err().unwrap().contains("prefill"));
        assert!(parse(prefill, false).is_ok());

        // `none` hides the tools, which also permits structured output.
        let none = params(json!({"input":"x","tools":[weather_tool()],"tool_choice":"none",
            "text":{"format":{"type":"json_object"}}}));
        assert!(none.tools.is_none());
        assert_eq!(none.response_format, ResponseFormat::JsonObject);
        let named = params(json!({"input":"x","tools":[weather_tool()],"tool_choice":{"type":"function","name":"lookup"}}));
        assert_eq!(named.tool_choice, Some(json!({"type":"function","function":{"name":"lookup"}})));
    }

    #[test]
    fn text_format_reaches_the_backend_and_is_validated_by_it() {
        for (format, expected) in [
            (Value::Null, ResponseFormat::Text),
            (json!({"type":"text"}), ResponseFormat::Text),
            (json!({"type":"json_object"}), ResponseFormat::JsonObject),
            (
                json!({"type":"json_schema","name":"r","schema":{"type":"object"},"description":null,"strict":true}),
                ResponseFormat::JsonSchema(json!({"type":"object"})),
            ),
        ] {
            let seen = Seen::default();
            let backend = Script { seen: seen.clone(), ..Default::default() };
            let (status, body) = post(backend, &json!({"input":"x","text":{"format":format}}));
            assert_eq!(status, "HTTP/1.1 200 OK", "{body}");
            assert_eq!(seen.lock().unwrap()[0].0.response_format, expected);
            let echoed = if format.is_null() { json!({"type":"text"}) } else { format };
            assert_eq!(body["text"]["format"], echoed);
        }
        let bad = json!({"input":"x","text":{"format":{"type":"json_schema","name":"r","schema":{"type":"array"}}}});
        let (status, body) = post(Script::default(), &bad);
        assert_eq!(status, "HTTP/1.1 400 Bad Request");
        assert_eq!(body["error"]["message"], "invalid text.format: expected an object schema");
    }

    #[test]
    fn models_resolve_echo_and_404_in_the_openai_format() {
        let request = |model: &str, stream: bool| json!({"model":model,"input":"hi","stream":stream}).to_string();
        let (backend, seen) = lora();
        let (_, body) = exchange(backend, "POST", "/v1/responses", &request("coder", false));
        let body: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(body["model"], "coder");
        assert_eq!(body["output"][0]["content"][0]["text"], "ran coder");
        assert_eq!(*seen.lock().unwrap(), [Some("coder".to_owned())]);
        let (_, sse) = exchange(lora().0, "POST", "/v1/responses", &request("writer", true));
        let events = sse_payloads(&sse);
        assert_eq!(events[0]["response"]["model"], "writer");
        assert_eq!(events.last().unwrap()["response"]["model"], "writer");

        for stream in [false, true] {
            let (backend, seen) = lora();
            let (status, body) = exchange(backend, "POST", "/v1/responses", &request("ghost", stream));
            assert_eq!(status, "HTTP/1.1 404 Not Found");
            let body: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(body["error"]["type"], "model_not_found");
            assert_eq!(body["error"]["code"], "model_not_found");
            assert!(body.get("type").is_none() && seen.lock().unwrap().is_empty());
        }
        // Rejected by the worker instead of the pre-flight catalog.
        let (status, body) = exchange(StrictSingle, "POST", "/v1/responses", &request("ghost", false));
        assert_eq!(status, "HTTP/1.1 404 Not Found");
        assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["error"]["type"], "model_not_found");
        let (_, sse) = exchange(StrictSingle, "POST", "/v1/responses", &request("ghost", true));
        let events = events_named(&sse);
        assert_eq!(events, ["response.created", "response.in_progress", "response.failed", "error"]);
    }

    fn events_named(sse: &str) -> Vec<String> {
        events(sse).iter().map(|e| e["type"].as_str().unwrap().to_owned()).collect()
    }

    #[test]
    fn a_missing_key_gets_an_openai_401() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
        client.write_all(b"POST /v1/responses HTTP/1.1\r\nContent-Length: 13\r\n\r\n{\"input\":\"x\"}").unwrap();
        let config = ServeConfig { api_key: Some("secret".into()), ..Default::default() };
        serve_connections([Ok(listener.accept().unwrap().0)], Script::default(), config).unwrap();
        let mut response = String::new();
        client.read_to_string(&mut response).unwrap();
        let (head, body) = response.split_once("\r\n\r\n").unwrap();
        assert!(head.starts_with("HTTP/1.1 401 Unauthorized"), "{head}");
        let body: Value = serde_json::from_str(body).unwrap();
        assert_eq!(body, json!({"error":{"type":"authentication_error","message":"invalid or missing API key"}}));
    }

    #[test]
    fn repeated_tool_refusals_stop_without_the_backend() {
        let mut input = vec![json!({"role":"user","content":"Do it."})];
        for i in 0..8 {
            let id = format!("c{i}");
            input.push(json!({"type":"function_call","call_id":id,"name":"Shell","arguments":"{}"}));
            input.push(json!({"type":"function_call_output","call_id":id,"output":"Permission denied"}));
        }
        let request = json!({"input":input});
        for streaming in [false, true] {
            let seen = Seen::default();
            let backend = Script { seen: seen.clone(), ..Default::default() };
            let response = if streaming {
                stream(backend, request.clone()).pop().unwrap()["response"].clone()
            } else {
                post(backend, &request).1
            };
            assert_eq!(response["status"], "completed");
            let text = response["output"][0]["content"][0]["text"].as_str().unwrap();
            assert!(text.contains("refused 8 times") && text.contains("Shell"), "{text}");
            assert!(seen.lock().unwrap().is_empty());
        }
        let mut bypass = request;
        bypass["refusal_guard"] = json!(false);
        let seen = Seen::default();
        post(Script { seen: seen.clone(), ..Default::default() }, &bypass);
        assert_eq!(seen.lock().unwrap().len(), 1);
    }

    #[test]
    fn text_only_backends_reject_visual_input() {
        let image = json!([{"type":"input_image","image_url":"data:image/png;base64,AA=="}]);
        let video = json!([{"type":"input_video","video_url":"https://example.com/a.mp4"}]);
        for input in [
            json!([{"role":"user","content":image}]),
            json!([{"type":"message","role":"user","content":video}]),
            json!([{"role":"user","content":"x"},{"type":"function_call","call_id":"c","name":"f","arguments":"{}"},
                {"type":"function_call_output","call_id":"c","output":image}]),
        ] {
            let backend = Script { text_only: true, ..Default::default() };
            let (status, body) = post(backend, &json!({"input":input}));
            assert_eq!(status, "HTTP/1.1 400 Bad Request");
            assert_eq!(body, json!({"error":{"type":"invalid_request_error","message":"this backend is text-only"}}));
        }
        let (status, _) = post(Script { text_only: true, ..Default::default() }, &json!({"input":"x"}));
        assert_eq!(status, "HTTP/1.1 200 OK");
    }

    #[test]
    fn ordered_backends_keep_schema_and_argument_key_order() {
        let schema = r#"{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"integer"}},"required":["zeta"]}"#;
        let body = format!(
            r#"{{"input":[{{"role":"user","content":"x"}},
                {{"type":"function_call","call_id":"c","name":"f","arguments":"{{\"z\":1,\"a\":2}}"}},
                {{"type":"function_call_output","call_id":"c","output":"ok"}}],
                "tools":[{{"type":"function","name":"bare"}},{{"parameters":{schema},"name":"f","type":"function"}}]}}"#
        );
        let seen = Seen::default();
        let backend = Script { ordered: true, seen: seen.clone(), ..Default::default() };
        let (status, response) = exchange(backend, "POST", "/v1/responses", &body);
        assert_eq!(status, "HTTP/1.1 200 OK", "{response}");
        let seen = seen.lock().unwrap();
        let wire = seen[0].1.as_ref().unwrap();
        let tools = wire.tools_json.as_ref().unwrap();
        assert!(tools.contains(&format!(r#""parameters":{schema}"#)), "{tools}");
        assert!(wire.messages_json.contains(r#"{\"z\":1,\"a\":2}"#), "{}", wire.messages_json);
        assert_eq!(serde_json::from_str::<Vec<Value>>(tools).unwrap(), *seen[0].0.tools.as_ref().unwrap());
    }
}
