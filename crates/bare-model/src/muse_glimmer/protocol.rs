//! Muse Glimmer 1.5 chat protocol: Jinja-identical prompt rendering, ATEM tools,
//! multi-recipient streaming demux, and structured-output gating.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use serde_json::{Map, Value};

use crate::structured::{Schema, StructuredSampler, TokenVocabulary};

pub const BOS_ID: u32 = 200000;
pub const EOS_ID: u32 = 200001;
pub const EOM_ID: u32 = 200007;
pub const EOT_ID: u32 = 200008;
pub const START_ID: u32 = 200022;
pub const MESSAGE_ID: u32 = 200023;
pub const SPECIAL_MIN: u32 = 200000;
pub const STOP_IDS: [u32; 2] = [EOS_ID, EOT_ID];

const DEFAULT_BOS: &str = "<|begin_of_text|>";
const DEFAULT_CUTOFF: &str = "2026-02-28";
const IDENTITY: &str =
    "You are an open source large language model trained by Meta Superintelligence Labs";

/// Ordered JSON value that preserves object insertion order, matching Python `dict`.
#[derive(Debug, Clone, PartialEq)]
pub enum Ordered {
    Null,
    Bool(bool),
    Number(String),
    String(String),
    Array(Vec<Ordered>),
    Object(Vec<(String, Ordered)>),
}

impl Ordered {
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut p = Parser { s: text.as_bytes(), i: 0 };
        let v = p.value()?;
        p.skip_ws();
        if p.i != p.s.len() {
            return Err("trailing JSON data".into());
        }
        Ok(v)
    }

    pub fn from_value(value: &Value) -> Self {
        match value {
            Value::Null => Self::Null,
            Value::Bool(b) => Self::Bool(*b),
            Value::Number(n) => Self::Number(n.to_string()),
            Value::String(s) => Self::String(s.clone()),
            Value::Array(a) => Self::Array(a.iter().map(Self::from_value).collect()),
            Value::Object(m) => Self::Object(m.iter().map(|(k, v)| (k.clone(), Self::from_value(v))).collect()),
        }
    }

    pub fn to_value(&self) -> Value {
        match self {
            Self::Null => Value::Null,
            Self::Bool(b) => Value::Bool(*b),
            Self::Number(n) => n
                .parse::<serde_json::Number>()
                .map(Value::Number)
                .unwrap_or_else(|_| Value::String(n.clone())),
            Self::String(s) => Value::String(s.clone()),
            Self::Array(a) => Value::Array(a.iter().map(Self::to_value).collect()),
            Self::Object(m) => {
                let mut map = Map::new();
                for (k, v) in m {
                    map.insert(k.clone(), v.to_value());
                }
                Value::Object(map)
            }
        }
    }

    /// Compact JSON with the original key order and number spelling.
    fn json(&self) -> String {
        match self {
            Self::Array(a) => format!("[{}]", a.iter().map(Self::json).collect::<Vec<_>>().join(",")),
            Self::Object(m) => {
                let fields = m.iter().map(|(k, v)| format!("{}:{}", Value::from(k.as_str()), v.json()));
                format!("{{{}}}", fields.collect::<Vec<_>>().join(","))
            }
            Self::String(s) => Value::from(s.as_str()).to_string(),
            other => py_dumps(other),
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    fn as_object(&self) -> Option<&[(String, Ordered)]> {
        match self {
            Self::Object(m) => Some(m),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[Ordered]> {
        match self {
            Self::Array(a) => Some(a),
            _ => None,
        }
    }

    fn get(&self, key: &str) -> Option<&Ordered> {
        self.as_object()?.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    fn is_truthy(&self) -> bool {
        match self {
            Self::Null => false,
            Self::Bool(b) => *b,
            Self::Number(n) => n != "0" && n != "0.0",
            Self::String(s) => !s.is_empty(),
            Self::Array(a) => !a.is_empty(),
            Self::Object(m) => !m.is_empty(),
        }
    }

    fn is_mapping(&self) -> bool {
        matches!(self, Self::Object(_))
    }
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
}

impl Parser<'_> {
    fn skip_ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\n' | b'\r' | b'\t') {
            self.i += 1;
        }
    }

    fn peek(&mut self) -> Result<u8, String> {
        self.skip_ws();
        self.s.get(self.i).copied().ok_or_else(|| "unexpected end of JSON".into())
    }

    fn eat(&mut self, b: u8) -> Result<(), String> {
        if self.peek()? != b {
            return Err(format!("expected {:?}", b as char));
        }
        self.i += 1;
        Ok(())
    }

    fn value(&mut self) -> Result<Ordered, String> {
        match self.peek()? {
            b'n' => self.lit(b"null", Ordered::Null),
            b't' => self.lit(b"true", Ordered::Bool(true)),
            b'f' => self.lit(b"false", Ordered::Bool(false)),
            b'"' => Ok(Ordered::String(self.string()?)),
            b'[' => self.array(),
            b'{' => self.object(),
            b'-' | b'0'..=b'9' => self.number(),
            other => Err(format!("unexpected JSON byte {other}")),
        }
    }

    fn lit(&mut self, lit: &[u8], value: Ordered) -> Result<Ordered, String> {
        self.skip_ws();
        if self.s.get(self.i..self.i + lit.len()) == Some(lit) {
            self.i += lit.len();
            Ok(value)
        } else {
            Err("invalid JSON literal".into())
        }
    }

    fn array(&mut self) -> Result<Ordered, String> {
        self.eat(b'[')?;
        let mut out = Vec::new();
        if self.peek()? == b']' {
            self.i += 1;
            return Ok(Ordered::Array(out));
        }
        loop {
            out.push(self.value()?);
            match self.peek()? {
                b',' => self.i += 1,
                b']' => {
                    self.i += 1;
                    return Ok(Ordered::Array(out));
                }
                _ => return Err("expected ',' or ']'".into()),
            }
        }
    }

    fn object(&mut self) -> Result<Ordered, String> {
        self.eat(b'{')?;
        let mut out = Vec::new();
        if self.peek()? == b'}' {
            self.i += 1;
            return Ok(Ordered::Object(out));
        }
        loop {
            self.skip_ws();
            let key = self.string()?;
            self.eat(b':')?;
            out.push((key, self.value()?));
            match self.peek()? {
                b',' => self.i += 1,
                b'}' => {
                    self.i += 1;
                    return Ok(Ordered::Object(out));
                }
                _ => return Err("expected ',' or '}'".into()),
            }
        }
    }

    fn string(&mut self) -> Result<String, String> {
        self.eat(b'"')?;
        let mut out = String::new();
        while self.i < self.s.len() {
            let b = self.s[self.i];
            self.i += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = *self.s.get(self.i).ok_or("unterminated escape")?;
                    self.i += 1;
                    match esc {
                        b'"' | b'\\' | b'/' => out.push(esc as char),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex = self.s.get(self.i..self.i + 4).ok_or("bad unicode escape")?;
                            self.i += 4;
                            let code = u32::from_str_radix(std::str::from_utf8(hex).unwrap(), 16)
                                .map_err(|_| "bad unicode escape")?;
                            out.push(char::from_u32(code).ok_or("bad unicode scalar")?);
                        }
                        _ => return Err("invalid JSON escape".into()),
                    }
                }
                _ => {
                    let start = self.i - 1;
                    while self.i < self.s.len() && self.s[self.i] != b'"' && self.s[self.i] != b'\\' {
                        self.i += 1;
                    }
                    out.push_str(std::str::from_utf8(&self.s[start..self.i]).map_err(|e| e.to_string())?);
                }
            }
        }
        Err("unterminated JSON string".into())
    }

    fn number(&mut self) -> Result<Ordered, String> {
        self.skip_ws();
        let start = self.i;
        if self.s.get(self.i) == Some(&b'-') {
            self.i += 1;
        }
        while self.i < self.s.len() && self.s[self.i].is_ascii_digit() {
            self.i += 1;
        }
        if self.s.get(self.i) == Some(&b'.') {
            self.i += 1;
            while self.i < self.s.len() && self.s[self.i].is_ascii_digit() {
                self.i += 1;
            }
        }
        if matches!(self.s.get(self.i), Some(b'e' | b'E')) {
            self.i += 1;
            if matches!(self.s.get(self.i), Some(b'+' | b'-')) {
                self.i += 1;
            }
            while self.i < self.s.len() && self.s[self.i].is_ascii_digit() {
                self.i += 1;
            }
        }
        let raw = std::str::from_utf8(&self.s[start..self.i]).map_err(|e| e.to_string())?;
        if raw.is_empty() || raw == "-" {
            return Err("invalid JSON number".into());
        }
        Ok(Ordered::Number(raw.to_owned()))
    }
}

/// Python `json.dumps(..., ensure_ascii=False)` with default separators.
pub fn py_dumps(value: &Ordered) -> String {
    let mut out = String::new();
    dump_into(value, &mut out);
    out
}

fn dump_into(value: &Ordered, out: &mut String) {
    match value {
        Ordered::Null => out.push_str("null"),
        Ordered::Bool(true) => out.push_str("true"),
        Ordered::Bool(false) => out.push_str("false"),
        Ordered::Number(n) => out.push_str(n),
        Ordered::String(s) => dump_string(s, out),
        Ordered::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                dump_into(item, out);
            }
            out.push(']');
        }
        Ordered::Object(map) => {
            out.push('{');
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                dump_string(k, out);
                out.push_str(": ");
                dump_into(v, out);
            }
            out.push('}');
        }
    }
}

fn dump_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn local_today() -> String {
    let mut t: libc::time_t = 0;
    unsafe { libc::time(&mut t) };
    let mut tm = std::mem::MaybeUninit::<libc::tm>::uninit();
    unsafe { libc::localtime_r(&t, tm.as_mut_ptr()) };
    let tm = unsafe { tm.assume_init() };
    format!("{:04}-{:02}-{:02}", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday)
}

fn esc(value: &str) -> String {
    value
        .replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn esc_header(value: &str) -> String {
    esc(value).replace(['\r', '\n'], " ")
}

fn esc_attr(value: &str) -> String {
    esc_header(value)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn render_content(content: Option<&Ordered>) -> String {
    match content {
        Some(Ordered::String(s)) => esc(s),
        Some(Ordered::Array(parts)) => {
            let mut out = String::new();
            for part in parts {
                let kind = part.get("type").and_then(Ordered::as_str).unwrap_or("");
                match kind {
                    "image" | "input_image" | "image_url" => out.push_str("<|patch|>"),
                    "video" | "input_video" | "video_url" => out.push_str("<|video|>"),
                    "text" | "input_text" | "output_text" => {
                        out.push_str(&esc(part.get("text").and_then(Ordered::as_str).unwrap_or("")));
                    }
                    _ => {}
                }
            }
            out
        }
        _ => String::new(),
    }
}

fn replace_effort(text: &str) -> String {
    text.replace("Reasoning effort", "Reasoning strength")
        .replace("Reasoning Effort", "Reasoning Strength")
        .replace("reasoning effort", "reasoning strength")
        .replace("REASONING EFFORT", "REASONING STRENGTH")
}

fn strength_of(effort: &str) -> Result<u32, String> {
    match effort {
        "low" => Ok(8),
        "medium" => Ok(32),
        "high" => Ok(256),
        "xhigh" => Ok(512),
        other => Err(format!(
            "Unsupported reasoning_effort: {other}. Expected one of: low, medium, high, xhigh."
        )),
    }
}

fn tool_fn(tool: &Ordered) -> &Ordered {
    tool.get("function").unwrap_or(tool)
}

fn defer_flag(value: Option<&Ordered>) -> Option<bool> {
    match value {
        Some(Ordered::Bool(b)) => Some(*b),
        Some(v) if v.is_truthy() => Some(true),
        Some(_) => Some(false),
        None => None,
    }
}

fn fn_line(name: &str, func: &Ordered, deferred: bool, mode: &str) -> String {
    let desc = func
        .get("description")
        .and_then(Ordered::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("");
    if deferred {
        let desc = if mode == "tool_name_only" {
            "[deferred: use tool_search to load full schema]".to_string()
        } else {
            format!("{desc} [deferred: use tool_search to load full schema]")
        };
        format!(
            "\n{{\"name\": {}, \"description\": {}, \"defer_loading\": true}}",
            esc(&py_dumps(&Ordered::String(name.to_owned()))),
            esc(&py_dumps(&Ordered::String(desc)))
        )
    } else {
        let params = func.get("parameters").filter(|p| p.is_truthy()).cloned().unwrap_or(Ordered::Object(vec![]));
        let rendered = if params.as_object().is_some_and(|m| m.is_empty()) {
            "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_string()
        } else if let Some(map) = params.as_object() {
            if map.iter().all(|(k, _)| k != "additionalProperties") {
                let dumped = py_dumps(&params);
                format!("{}, \"additionalProperties\": false}}", &dumped[..dumped.len() - 1])
            } else {
                py_dumps(&params)
            }
        } else {
            py_dumps(&params)
        };
        format!(
            "\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}",
            esc(&py_dumps(&Ordered::String(name.to_owned()))),
            esc(&py_dumps(&Ordered::String(desc.to_owned()))),
            esc(&rendered)
        )
    }
}

fn render_tool_defs(tools: &[Ordered], mode: &str) -> String {
    let mut out = String::from(concat!(
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n",
        "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n",
        "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n",
        "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n",
        "</atem:invoke>\n</atem:function_calls>\n\n",
        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. ",
        "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n",
        "Here are the functions available in JSONSchema format:\n",
    ));
    let mut meta = String::new();
    let mut fns = String::new();
    let mut loose = false;
    for tool in tools {
        if tool.get("type").and_then(Ordered::as_str) == Some("namespace") {
            let ns_deferred = tool.get("defer_loading").is_some_and(Ordered::is_truthy);
            let mut ns_desc = tool
                .get("description")
                .and_then(Ordered::as_str)
                .unwrap_or("")
                .to_string();
            let members = tool.get("tools").and_then(Ordered::as_array).unwrap_or(&[]);
            let mut any_deferred = false;
            let mut any_eager = false;
            for m in members {
                match defer_flag(tool_fn(m).get("defer_loading")) {
                    Some(false) => any_eager = true,
                    _ => any_deferred = true,
                }
            }
            if ns_deferred {
                ns_desc = if mode == "tool_name_only" {
                    "[deferred: use tool_search to load descriptions and schemas]".into()
                } else if ns_desc.is_empty() {
                    "[deferred: use tool_search to discover functions]".into()
                } else {
                    format!("{ns_desc} [deferred: use tool_search to discover functions]")
                };
            }
            let name = tool.get("name").and_then(Ordered::as_str).unwrap_or("");
            meta.push_str(&format!(
                "\n{{\"name\": {}, \"description\": {}{}}}",
                esc(&py_dumps(&Ordered::String(name.to_owned()))),
                esc(&py_dumps(&Ordered::String(ns_desc))),
                if ns_deferred { ", \"has_deferred_functions\": true" } else { "" }
            ));
            for m in members {
                let mfn = tool_fn(m);
                let eager = any_deferred
                    && any_eager
                    && mfn.get("defer_loading").is_some()
                    && defer_flag(mfn.get("defer_loading")) == Some(false);
                if !ns_deferred || eager || mode == "tool_name_only" {
                    let deferred = if ns_deferred {
                        !eager
                    } else {
                        mfn.get("defer_loading").is_some_and(Ordered::is_truthy)
                    };
                    let fname = mfn.get("name").and_then(Ordered::as_str).unwrap_or("");
                    fns.push_str(&fn_line(&format!("{name}.{fname}"), mfn, deferred, mode));
                }
            }
        } else {
            let func = tool_fn(tool);
            if !loose {
                meta.push_str("\n{\"name\": \"\", \"description\": \"\"}");
                loose = true;
            }
            let name = func.get("name").and_then(Ordered::as_str).unwrap_or("");
            let deferred = func.get("defer_loading").is_some_and(Ordered::is_truthy);
            fns.push_str(&fn_line(name, func, deferred, mode));
        }
    }
    out.push_str("// Tool metadata");
    out.push_str(&meta);
    out.push_str("\n// Function schemas");
    out.push_str(&fns);
    out.push_str(concat!(
        "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n",
        "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n",
        "to=example_tool_name_1.example_function_name_1\n\n",
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n",
        "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n",
        "</atem:invoke>\n</atem:function_calls>\n\n",
        "to=example_tool_name_2.example_function_name_2\n\n",
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n",
        "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n",
        "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n",
        "</atem:invoke>\n</atem:function_calls>\n\n",
        "Tool Use Constraints:\n",
        "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.",
    ));
    out
}

fn render_valid_recipients(tools: Option<&[Ordered]>) -> String {
    let mut recipients = vec!["\"self\"".to_string()];
    let mut out = String::from(concat!(
        "Use the appropriate recipient for each message:\n\n",
        "- \"self\": private reasoning and tool planning.\n",
    ));
    recipients.push("\"commentary\"".into());
    out.push_str("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
    if let Some(tools) = tools.filter(|t| !t.is_empty()) {
        let mut first = None;
        let mut names = Vec::new();
        for tool in tools {
            if tool.get("type").and_then(Ordered::as_str) == Some("namespace") {
                let name = tool.get("name").and_then(Ordered::as_str).unwrap_or("");
                names.push(format!("{name}.*"));
            } else if first.is_none() {
                let name = tool_fn(tool).get("name").and_then(Ordered::as_str).unwrap_or("");
                first = Some(name.to_string());
                names.push(format!("[func_name] (e.g., {name})"));
            }
        }
        names.sort();
        names.dedup();
        for name in names {
            recipients.push(format!("\"{}\"", esc_header(&name)));
        }
        out.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    recipients.push("\"user\"".into());
    out.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n");
    out.push_str("\n# Valid recipients: ");
    out.push_str(&recipients.join(", "));
    out.push('.');
    out
}

fn render_atem(tc: &Ordered) -> Result<String, String> {
    let func = tc.get("function").ok_or("tool_call missing function")?;
    let name = func.get("name").and_then(Ordered::as_str).unwrap_or("");
    let mut args = func.get("arguments").cloned().unwrap_or(Ordered::Object(vec![]));
    if let Ordered::String(s) = &args {
        args = Ordered::parse(s)?;
    }
    let Some(map) = args.as_object() else {
        return Err("This chat template requires tool_call.function.arguments to be a dict (mapping). The jinja sandbox has no JSON parser, so deserialize the arguments string before calling apply_chat_template.".into());
    };
    let mut out = format!(
        "<atem:function_calls>\n<atem:invoke name=\"{}\">\n",
        esc_attr(name)
    );
    for (k, v) in map {
        out.push_str(&format!("<atem:parameter name=\"{}\">", esc_attr(k)));
        match v {
            Ordered::Bool(true) => out.push_str("true"),
            Ordered::Bool(false) => out.push_str("false"),
            Ordered::Null => out.push_str("null"),
            Ordered::Object(_) | Ordered::Array(_) => out.push_str(&esc(&py_dumps(v))),
            Ordered::String(s) => out.push_str(&esc(s)),
            Ordered::Number(n) => out.push_str(&esc(n)),
        }
        out.push_str("</atem:parameter>\n");
    }
    out.push_str("</atem:invoke>\n</atem:function_calls>");
    Ok(out)
}

fn resolve_tool_name(message: &Ordered, messages: &[Ordered]) -> Result<String, String> {
    if let Some(name) = message.get("name").and_then(Ordered::as_str).filter(|s| !s.is_empty()) {
        return Ok(name.to_string());
    }
    let tcid = message.get("tool_call_id");
    let mut name = tcid.and_then(Ordered::as_str).unwrap_or("").to_string();
    if let Some(id) = tcid.and_then(Ordered::as_str) {
        for m in messages {
            if let Some(calls) = m.get("tool_calls").and_then(Ordered::as_array) {
                for tc in calls {
                    if tc.get("id").and_then(Ordered::as_str) == Some(id) {
                        if let Some(n) = tc.get("function").and_then(|f| f.get("name")).and_then(Ordered::as_str) {
                            name = n.to_string();
                        }
                    }
                }
            }
        }
    }
    if name.is_empty() {
        Err("tool message has no name and no matching tool_call_id".into())
    } else {
        Ok(name)
    }
}

/// Chat-template kwargs matching `chat_template.jinja`.
#[derive(Debug, Clone)]
pub struct MuseRenderOptions<'a> {
    pub reasoning_effort: &'a str,
    pub current_date: Option<&'a str>,
    pub cutoff_date: &'a str,
    pub tools: Option<&'a [Value]>,
    pub response_format: Option<&'a Value>,
    pub add_generation_prompt: bool,
    pub bos_token: &'a str,
    pub deferred_render_mode: &'a str,
}

impl Default for MuseRenderOptions<'_> {
    fn default() -> Self {
        Self {
            reasoning_effort: "xhigh",
            current_date: None,
            cutoff_date: DEFAULT_CUTOFF,
            tools: None,
            response_format: None,
            add_generation_prompt: true,
            bos_token: DEFAULT_BOS,
            deferred_render_mode: "tool_name_and_description",
        }
    }
}

/// Render a Muse Glimmer chat prompt from `serde_json` messages.
/// Object key order follows the `Value` map (sorted unless `preserve_order` is enabled).
pub fn render_chat(messages: &[Value], opts: &MuseRenderOptions<'_>) -> Result<String, String> {
    let ordered: Vec<Ordered> = messages.iter().map(Ordered::from_value).collect();
    let tools = opts.tools.map(|t| t.iter().map(Ordered::from_value).collect::<Vec<_>>());
    let format = opts.response_format.map(Ordered::from_value);
    render_ordered(&ordered, tools.as_deref(), format.as_ref(), opts)
}

/// Render from JSON text so object key order matches the official Jinja template.
pub fn render_chat_json(messages_json: &str, options_json: &str) -> Result<String, String> {
    let messages = Ordered::parse(messages_json)?;
    let options = if options_json.trim().is_empty() {
        Ordered::Object(vec![])
    } else {
        Ordered::parse(options_json)?
    };
    let msgs = messages.as_array().ok_or("messages must be a JSON array")?;
    let effort = options.get("reasoning_effort").and_then(Ordered::as_str).unwrap_or("xhigh");
    let today = local_today();
    let current = match options.get("current_date") {
        Some(Ordered::Null) => None,
        Some(v) => v.as_str(),
        None => Some(today.as_str()),
    };
    let cutoff = options.get("cutoff_date").and_then(Ordered::as_str).unwrap_or(DEFAULT_CUTOFF);
    let tools = options.get("tools").and_then(Ordered::as_array);
    let format = options.get("response_format");
    let add = options.get("add_generation_prompt").map(Ordered::is_truthy).unwrap_or(true);
    let bos = options.get("bos_token").and_then(Ordered::as_str).unwrap_or(DEFAULT_BOS);
    let mode = options
        .get("deferred_render_mode")
        .and_then(Ordered::as_str)
        .unwrap_or("tool_name_and_description");
    let opts = MuseRenderOptions {
        reasoning_effort: effort,
        current_date: current,
        cutoff_date: cutoff,
        tools: None,
        response_format: None,
        add_generation_prompt: add,
        bos_token: bos,
        deferred_render_mode: mode,
    };
    render_ordered(msgs, tools, format, &opts)
}

fn render_ordered(
    messages: &[Ordered],
    tools: Option<&[Ordered]>,
    response_format: Option<&Ordered>,
    opts: &MuseRenderOptions<'_>,
) -> Result<String, String> {
    let strength = strength_of(opts.reasoning_effort)?;
    let tools = tools.filter(|t| !t.is_empty());
    let mut rest = messages;
    let mut instructions = None;
    if let Some((first, tail)) = messages.split_first() {
        if matches!(first.get("role").and_then(Ordered::as_str), Some("system" | "developer")) {
            let text = replace_effort(&render_content(first.get("content")));
            if !text.is_empty() {
                instructions = Some(text);
            }
            rest = tail;
        }
    }
    let mut parts = vec![
        IDENTITY.to_string(),
        format!("Knowledge cutoff: {}.", opts.cutoff_date),
    ];
    if let Some(date) = opts.current_date.filter(|d| !d.is_empty()) {
        parts.push(format!("Current date: {date}."));
    }
    if let Some(text) = &instructions {
        parts.push(text.clone());
    }
    if let Some(tools) = tools {
        parts.push(render_tool_defs(tools, opts.deferred_render_mode));
    }
    if let Some(fmt) = response_format {
        if fmt.get("type").and_then(Ordered::as_str) == Some("json_schema") {
            if let Some(schema) = fmt.get("json_schema").and_then(|j| j.get("schema")).filter(|s| s.is_mapping()) {
                parts.push(format!(
                    "In your final response to the user's latest message the output must adhere to the following json schema: {}",
                    esc(&py_dumps(schema))
                ));
            }
        }
    }
    let probe = instructions.as_deref().unwrap_or("").to_ascii_lowercase();
    if !probe.contains("reasoning strength:") {
        parts.push(format!("Reasoning strength: {strength}."));
    }
    parts.push(render_valid_recipients(tools));

    let mut out = String::from(opts.bos_token);
    out.push_str("<|start|>system<|message|>");
    out.push_str(&parts.join("\n\n"));
    out.push_str("<|eot|>");

    for (i, message) in rest.iter().enumerate() {
        let role = message.get("role").and_then(Ordered::as_str).unwrap_or("");
        let end_token = if i + 1 < rest.len()
            && rest[i + 1].get("role").and_then(Ordered::as_str) == Some(role)
        {
            "<|eom|>"
        } else {
            "<|eot|>"
        };
        match role {
            "system" | "developer" => {
                out.push_str(&format!("<|start|>{role}<|message|>"));
                out.push_str(&render_content(message.get("content")));
                out.push_str("<|eot|>");
            }
            "user" => {
                out.push_str("<|start|>user<|message|>");
                if message.get("render_timestamp").is_some_and(Ordered::is_truthy) {
                    if let Some(ts) = message.get("timestamp").and_then(Ordered::as_str).filter(|s| !s.is_empty()) {
                        out.push_str(&format!("[{}] ", esc_header(ts)));
                    }
                }
                out.push_str(&render_content(message.get("content")));
                out.push_str("<|eot|>");
            }
            "tool" => {
                let tname = resolve_tool_name(message, messages)?;
                out.push_str("<|start|>tool ");
                out.push_str(&esc_header(&tname));
                out.push_str("<|message|><tool_output name=\"");
                out.push_str(&esc_attr(&tname));
                out.push_str("\">\n");
                out.push_str(&render_content(message.get("content")));
                out.push_str("\n</tool_output><|eot|>");
            }
            "assistant" => {
                let reasoning = message
                    .get("reasoning_content")
                    .or_else(|| message.get("reasoning"))
                    .and_then(Ordered::as_str)
                    .filter(|s| !s.is_empty());
                if let Some(text) = reasoning {
                    out.push_str("<|start|>assistant to=self<|message|>");
                    out.push_str(&esc(text));
                    out.push_str("<|eom|>");
                }
                let body = render_content(message.get("content"));
                if let Some(calls) = message.get("tool_calls").and_then(Ordered::as_array).filter(|c| !c.is_empty()) {
                    if !body.is_empty() {
                        out.push_str("<|start|>assistant to=commentary<|message|>");
                        out.push_str(&body);
                        out.push_str("<|eom|>");
                    }
                    for (j, tc) in calls.iter().enumerate() {
                        let name = tc
                            .get("function")
                            .and_then(|f| f.get("name"))
                            .and_then(Ordered::as_str)
                            .unwrap_or("");
                        out.push_str("<|start|>assistant to=");
                        out.push_str(&esc_header(name));
                        out.push_str("<|message|>");
                        out.push_str(&render_atem(tc)?);
                        out.push_str(if j + 1 == calls.len() { end_token } else { "<|eom|>" });
                    }
                } else if !body.is_empty() || reasoning.is_none() {
                    let recipient = message
                        .get("recipient")
                        .and_then(Ordered::as_str)
                        .filter(|s| !s.is_empty())
                        .unwrap_or("user");
                    let end_turn = match recipient {
                        "user" => true,
                        "self" | "commentary" => false,
                        _ => message.get("end_turn").map(Ordered::is_truthy).unwrap_or(false),
                    };
                    out.push_str("<|start|>assistant to=");
                    out.push_str(&esc_header(recipient));
                    out.push_str("<|message|>");
                    out.push_str(&body);
                    out.push_str(if end_turn { "<|eot|>" } else { "<|eom|>" });
                }
            }
            _ => {}
        }
    }
    if opts.add_generation_prompt {
        out.push_str("<|start|>assistant");
    }
    Ok(out)
}

/// Declared callable names, including `namespace.function` aliases.
pub fn declared_tool_names(tools: &[Value]) -> Vec<String> {
    let mut names = Vec::new();
    for tool in tools {
        if tool["type"] == "namespace" {
            let ns = tool["name"].as_str().unwrap_or("");
            if let Some(members) = tool["tools"].as_array() {
                for m in members {
                    let func = m.get("function").unwrap_or(m);
                    if let Some(n) = func["name"].as_str() {
                        names.push(n.to_string());
                        if !ns.is_empty() {
                            names.push(format!("{ns}.{n}"));
                        }
                    }
                }
            }
        } else {
            let func = tool.get("function").unwrap_or(tool);
            if let Some(n) = func["name"].as_str() {
                names.push(n.to_string());
            }
        }
    }
    names
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MuseToolChoice {
    Auto,
    None,
    Required,
    Named(String),
}

impl MuseToolChoice {
    /// Accepts OpenAI (`auto`/`none`/`required`/named function) and Anthropic
    /// (`auto`/`none`/`any`/`tool`) `tool_choice` values.
    pub fn parse(value: &Value) -> Result<Self, String> {
        match value {
            Value::Null => Ok(Self::Auto),
            Value::String(s) => match s.as_str() {
                "auto" => Ok(Self::Auto),
                "none" => Ok(Self::None),
                "required" | "any" => Ok(Self::Required),
                other => Ok(Self::Named(other.to_string())),
            },
            Value::Object(_) => {
                let kind = value["type"].as_str().unwrap_or("");
                match kind {
                    "auto" | "" if value.get("function").is_none() && value.get("name").is_none() => Ok(Self::Auto),
                    "none" => Ok(Self::None),
                    "required" | "any" => Ok(Self::Required),
                    "function" => value["function"]["name"]
                        .as_str()
                        .or_else(|| value["name"].as_str())
                        .map(|n| Self::Named(n.to_string()))
                        .ok_or_else(|| "named tool_choice missing function name".into()),
                    "tool" => value["name"]
                        .as_str()
                        .map(|n| Self::Named(n.to_string()))
                        .ok_or_else(|| "named tool_choice missing tool name".into()),
                    _ if value["function"]["name"].as_str().is_some() => {
                        Ok(Self::Named(value["function"]["name"].as_str().unwrap().into()))
                    }
                    other => Err(format!("unsupported tool_choice type {other:?}")),
                }
            }
            _ => Err("tool_choice must be a string or object".into()),
        }
    }

    pub fn allows_tools(&self) -> bool {
        !matches!(self, Self::None)
    }

    pub fn allows_name(&self, name: &str) -> bool {
        match self {
            Self::None => false,
            Self::Named(want) => want == name || name.ends_with(&format!(".{want}")) || want.ends_with(&format!(".{name}")),
            _ => true,
        }
    }
}

static BOOT_NONCE: OnceLock<u64> = OnceLock::new();
static CALL_COUNTER: AtomicU64 = AtomicU64::new(0);

pub fn boot_nonce() -> u64 {
    *BOOT_NONCE.get_or_init(|| {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(1);
        nanos ^ ((std::process::id() as u64).rotate_left(32))
    })
}

pub fn next_tool_call_id() -> String {
    format!("call_{:x}_{}", boot_nonce(), CALL_COUNTER.fetch_add(1, Ordering::Relaxed))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MuseStreamEvent {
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
enum ParseState {
    Idle,
    Header,
    Body,
    Finished,
}

/// Token-by-token demuxer. Header bytes and special IDs never leak, including on
/// mid-header cancellation, EOF, or a malformed recipient.
pub struct MuseStreamParser {
    tools: Vec<String>,
    declarations: Vec<Value>,
    choice: MuseToolChoice,
    state: ParseState,
    header: String,
    body: String,
    recipient: String,
    next_index: usize,
    json_armed: bool,
}

impl MuseStreamParser {
    pub fn new(tools: &[Value], choice: MuseToolChoice, generation_prompt_open: bool) -> Self {
        let mut parser = Self {
            tools: declared_tool_names(tools),
            declarations: tools.to_vec(),
            choice,
            state: ParseState::Idle,
            header: String::new(),
            body: String::new(),
            recipient: String::new(),
            next_index: 0,
            json_armed: false,
        };
        if generation_prompt_open {
            parser.state = ParseState::Header;
            parser.header.push_str("assistant");
        }
        parser
    }

    pub fn in_user_body(&self) -> bool {
        self.state == ParseState::Body && self.recipient == "user"
    }

    /// Private reasoning is being written.
    pub fn in_reasoning_body(&self) -> bool {
        self.state == ParseState::Body && self.recipient == "self"
    }

    /// The arguments of a call are being written.
    pub fn in_tool_body(&self) -> bool {
        self.state == ParseState::Body && self.recipient == "tool"
    }

    /// Text that the user sees is being written.
    pub fn in_content_body(&self) -> bool {
        self.state == ParseState::Body && matches!(self.recipient.as_str(), "user" | "commentary")
    }

    pub fn json_mask_active(&self) -> bool {
        self.json_armed && self.in_user_body()
    }

    pub fn push_token(&mut self, id: u32, delta: &str) -> Vec<MuseStreamEvent> {
        let mut events = Vec::new();
        if self.state == ParseState::Finished {
            return events;
        }
        match id {
            START_ID => {
                self.close_message(&mut events);
                self.state = ParseState::Header;
                self.header.clear();
                self.body.clear();
                self.recipient.clear();
            }
            MESSAGE_ID => {
                if self.state == ParseState::Header {
                    self.open_body();
                }
            }
            EOM_ID | EOT_ID | EOS_ID => {
                self.close_message(&mut events);
                if matches!(id, EOT_ID | EOS_ID) {
                    self.state = ParseState::Finished;
                } else {
                    self.state = ParseState::Idle;
                }
            }
            _ if id >= SPECIAL_MIN => {}
            _ => match self.state {
                ParseState::Header => self.header.push_str(delta),
                ParseState::Body => {
                    self.body.push_str(delta);
                    if self.recipient != "tool" {
                        self.emit_body_delta(delta, &mut events);
                    }
                }
                ParseState::Idle | ParseState::Finished => {}
            },
        }
        events
    }

    pub fn finish(&mut self) -> Vec<MuseStreamEvent> {
        let mut events = Vec::new();
        if self.state == ParseState::Body {
            self.close_message(&mut events);
        }
        // Incomplete or malformed headers are discarded, never leaked.
        self.header.clear();
        self.body.clear();
        self.state = ParseState::Finished;
        events
    }

    fn open_body(&mut self) {
        let header = self.header.trim();
        let rest = header.strip_prefix("assistant").unwrap_or(header).trim();
        let recipient = rest.strip_prefix("to=").unwrap_or("").trim();
        self.recipient = recipient.to_string();
        let valid = matches!(recipient, "self" | "commentary" | "user")
            || (self.choice.allows_tools() && recipient == "tool")
            || self.callable(recipient).is_some();
        if !valid || recipient.is_empty() {
            self.recipient.clear();
            self.state = ParseState::Body;
            return;
        }
        if recipient == "user" {
            self.json_armed = true;
        }
        if recipient != "self" && recipient != "commentary" && recipient != "user" {
            self.recipient = "tool".into();
            // Keep the declared name in `header` for the eventual tool call.
            self.header = recipient.to_string();
        }
        self.state = ParseState::Body;
        self.body.clear();
    }

    /// The declared tool that `name` refers to, if the request allows calling it.
    fn callable(&self, name: &str) -> Option<String> {
        [Some(name), name.strip_prefix("functions.")]
            .into_iter()
            .flatten()
            .find(|name| self.choice.allows_name(name) && self.tools.iter().any(|n| n == name))
            .map(str::to_owned)
    }

    fn emit_body_delta(&self, delta: &str, events: &mut Vec<MuseStreamEvent>) {
        if delta.is_empty() || self.recipient.is_empty() {
            return;
        }
        match self.recipient.as_str() {
            "self" => events.push(MuseStreamEvent::Reasoning(delta.to_string())),
            "commentary" | "user" => events.push(MuseStreamEvent::Content(delta.to_string())),
            _ => {}
        }
    }

    fn close_message(&mut self, events: &mut Vec<MuseStreamEvent>) {
        if self.state != ParseState::Body {
            self.header.clear();
            return;
        }
        if self.recipient == "tool" {
            if let Some((name, args)) = parse_atem(&self.body) {
                if let Some(name) = self.callable(&name) {
                    let schema = tool_parameters(&self.declarations, &name);
                    let args = args.into_iter().map(|(key, raw)| {
                        let value = decode_atem_value(&raw, schema.map(|s| &s["properties"][&key]));
                        (key, value)
                    });
                    let arguments = Ordered::Object(args.collect()).json();
                    events.push(MuseStreamEvent::ToolCall {
                        index: self.next_index,
                        id: next_tool_call_id(),
                        name,
                        arguments,
                    });
                    self.next_index += 1;
                }
            }
        }
        self.body.clear();
        self.header.clear();
        self.recipient.clear();
    }
}

fn unescape_attr(value: &str) -> String {
    value
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

/// The called name and its parameters as written, in order.
fn parse_atem(body: &str) -> Option<(String, Vec<(String, String)>)> {
    let invoke = body.find("<atem:invoke")?;
    let after = &body[invoke..];
    let name_key = after.find("name=\"")? + 6;
    let name_end = after[name_key..].find('"')?;
    let name = unescape_attr(&after[name_key..name_key + name_end]);
    let mut args: Vec<(String, String)> = Vec::new();
    let mut rest = after;
    while let Some(at) = rest.find("<atem:parameter") {
        rest = &rest[at..];
        let key_at = rest.find("name=\"")? + 6;
        let key_end = rest[key_at..].find('"')?;
        let key = unescape_attr(&rest[key_at..key_at + key_end]);
        let open_end = rest.find('>')? + 1;
        let close = rest[open_end..].find("</atem:parameter>")?;
        args.retain(|(k, _)| *k != key);
        args.push((key, rest[open_end..open_end + close].to_owned()));
        rest = &rest[open_end + close + "</atem:parameter>".len()..];
    }
    Some((name, args))
}

/// JSON schema of the arguments of a declared tool.
fn tool_parameters<'a>(tools: &'a [Value], name: &str) -> Option<&'a Value> {
    tools.iter().find_map(|tool| {
        let func = |t: &'a Value| t.get("function").unwrap_or(t);
        if tool["type"] == "namespace" {
            let prefix = format!("{}.", tool["name"].as_str().unwrap_or(""));
            let name = name.strip_prefix(&prefix).unwrap_or(name);
            let mut members = tool["tools"].as_array()?.iter().map(func);
            return members.find(|f| f["name"] == name).map(|f| &f["parameters"]);
        }
        Some(func(tool)).filter(|f| f["name"] == name).map(|f| &f["parameters"])
    })
}

/// JSON types that a property schema accepts; empty if it does not say.
fn schema_types(schema: &Value) -> Vec<&str> {
    let own = match &schema["type"] {
        Value::String(one) => vec![one.as_str()],
        Value::Array(many) => many.iter().filter_map(Value::as_str).collect(),
        _ => vec![],
    };
    let variants = ["anyOf", "oneOf"].into_iter().filter_map(|key| schema[key].as_array()).flatten();
    own.into_iter().chain(variants.flat_map(schema_types)).collect()
}

/// ATEM writes strings and scalars bare, so only the schema tells `5` from `"5"`.
fn decode_atem_value(raw: &str, schema: Option<&Value>) -> Ordered {
    let types = schema.map(schema_types).unwrap_or_default();
    let text = || Ordered::String(raw.to_string());
    let Ok(value) = Ordered::parse(raw) else { return text() };
    let kind = match &value {
        Ordered::Null => "null",
        Ordered::Bool(_) => "boolean",
        Ordered::Number(n) if n.parse::<i64>().is_ok() => "integer",
        Ordered::Number(_) => "number",
        Ordered::String(_) => "string",
        Ordered::Array(_) => "array",
        Ordered::Object(_) => "object",
    };
    let accepted = if types.is_empty() {
        !matches!(kind, "string" | "integer" | "number")
    } else {
        kind != "string" && (types.contains(&kind) || (kind == "integer" && types.contains(&"number")))
    };
    if accepted { value } else { text() }
}

/// Prompt-end checkpoint: last `<|start|>assistant` generation prompt, inclusive.
pub fn prompt_end_checkpoint(ids: &[u32]) -> Option<usize> {
    ids.iter().rposition(|&id| id == START_ID).map(|i| i + 1)
}

/// Index of `<|start|>` that opens `assistant to=self`, if present.
pub fn reasoning_block_start(ids: &[u32], decode: impl Fn(&[u32]) -> String) -> Option<usize> {
    for (i, &id) in ids.iter().enumerate() {
        if id != START_ID {
            continue;
        }
        let end = ids[i + 1..]
            .iter()
            .position(|&t| t == MESSAGE_ID)
            .map(|p| i + 1 + p)
            .unwrap_or(ids.len());
        let header = decode(&ids[i + 1..end]);
        if header.contains("to=self") {
            return Some(i);
        }
    }
    None
}

/// Shared prefix length for a follow-up turn whose client stripped reasoning.
pub fn reasoning_stripped_reuse(live: &[u32], next_prompt: &[u32], decode: impl Fn(&[u32]) -> String) -> usize {
    let live_cut = reasoning_block_start(live, &decode).unwrap_or(live.len());
    if next_prompt.starts_with(&live[..live_cut]) {
        live_cut
    } else {
        live.iter().zip(next_prompt).take_while(|(a, b)| a == b).count()
    }
}

/// Muse Glimmer JSON / json_object sampling. Stop tokens are `<|eot|>` and EOS.
pub fn muse_structured_sampler<'a>(
    schema: &'a Schema,
    vocabulary: &'a TokenVocabulary,
    seed: Option<u64>,
) -> StructuredSampler<'a> {
    StructuredSampler::for_muse_glimmer(schema, vocabulary, seed)
}

/// Convenience: compile `json_schema` or a generic object grammar.
pub fn schema_for_response_format(format: &Value) -> Result<Schema, String> {
    match format["type"].as_str() {
        Some("json_object") => Ok(Schema::object()),
        Some("json_schema") => Schema::compile(&format["json_schema"]["schema"]),
        other => Err(format!("unsupported Muse Glimmer response_format {other:?}")),
    }
}
