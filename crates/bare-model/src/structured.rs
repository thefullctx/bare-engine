//! Incremental JSON grammar and token filtering for structured chat completions.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::rc::Rc;

use serde_json::{Map, Value};

use crate::qwen4_protocol::{
    EOS_TOKEN_IDS, SUPPORTED_REASONING_EFFORTS, THINK_CLOSE_ID, THINK_OPEN_ID, TOOL_OPEN_ID,
};
use crate::qwen4_shortlist::{QWEN4_BASE_VOCAB_SIZE, QWEN4_VOCAB_SIZE};

const MAX_DEPTH: usize = 64;
const OBJECT: u8 = 1;
const ARRAY: u8 = 2;
const STRING: u8 = 4;
const NUMBER: u8 = 8;
const INTEGER: u8 = 16;
const BOOLEAN: u8 = 32;
const NULL: u8 = 64;
const ALL: u8 = 127;

#[derive(Debug)]
pub enum Schema {
    Any,
    Never,
    Constraints(Box<Constraints>),
}

// serde_json represents integral literals as i64 or u64. Never round those
// through f64, including when the other operand is a decimal or exponent.
#[derive(Clone, Copy, Debug)]
enum Numeric {
    Integer(i128),
    Float(f64),
}

impl Numeric {
    fn from_number(n: &serde_json::Number) -> Self {
        if let Some(i) = n.as_i64() {
            Self::Integer(i.into())
        } else if let Some(i) = n.as_u64() {
            Self::Integer(i.into())
        } else {
            Self::Float(n.as_f64().expect("finite JSON number"))
        }
    }

    fn compare(self, other: Self) -> std::cmp::Ordering {
        use Numeric::{Float, Integer};
        match (self, other) {
            (Integer(a), Integer(b)) => a.cmp(&b),
            (Float(a), Float(b)) => a.partial_cmp(&b).expect("finite JSON numbers"),
            // Saturation beyond i128 is harmless relative to i64/u64 operands.
            (Integer(a), Float(b)) => a.cmp(&(b as i128)).then_with(|| {
                0.0_f64.partial_cmp(&b.fract()).expect("finite fraction")
            }),
            (Float(_), Integer(_)) => other.compare(self).reverse(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Bound {
    value: Numeric,
    exclusive: bool,
}

impl Bound {
    fn allows(self, n: Numeric, lower: bool) -> bool {
        let cmp = n.compare(self.value);
        if cmp.is_eq() { !self.exclusive } else { cmp.is_gt() == lower }
    }

    fn integer_limit(self, lower: bool) -> i128 {
        let i = match self.value {
            Numeric::Integer(i) => i,
            Numeric::Float(f) if f.fract() != 0.0 => {
                return if lower { f.ceil() } else { f.floor() } as i128;
            }
            Numeric::Float(f) => f as i128,
        };
        if !self.exclusive { i } else if lower { i.saturating_add(1) } else { i.saturating_sub(1) }
    }
}

#[derive(Debug)]
pub struct Constraints {
    types: u8,
    // Frozen at compilation in key order for exact and prefix lookup.
    properties: Vec<(String, Schema)>,
    required: BTreeSet<String>,
    additional: Schema,
    items: Schema,
    choices: Option<Vec<Value>>,
    constant: Option<Value>,
    any_of: Vec<Schema>,
    one_of: Vec<Schema>,
    minimum: Option<Bound>,
    maximum: Option<Bound>,
    min_length: usize,
    max_length: Option<usize>,
}

impl Default for Constraints {
    fn default() -> Self {
        Self {
            types: ALL,
            properties: Vec::new(),
            required: BTreeSet::new(),
            additional: Schema::Any,
            items: Schema::Any,
            choices: None,
            constant: None,
            any_of: Vec::new(),
            one_of: Vec::new(),
            minimum: None,
            maximum: None,
            min_length: 0,
            max_length: None,
        }
    }
}

fn type_bit(value: &Value) -> Result<u8, String> {
    match value.as_str() {
        Some("object") => Ok(OBJECT),
        Some("array") => Ok(ARRAY),
        Some("string") => Ok(STRING),
        Some("number") => Ok(NUMBER | INTEGER),
        Some("integer") => Ok(INTEGER),
        Some("boolean") => Ok(BOOLEAN),
        Some("null") => Ok(NULL),
        _ => Err(format!("unsupported schema type {value}")),
    }
}

impl Schema {
    pub fn object() -> Self {
        Self::Constraints(Box::new(Constraints {
            types: OBJECT,
            ..Constraints::default()
        }))
    }

    pub fn compile(value: &Value) -> Result<Self, String> {
        Self::compile_at(value, 0)
    }

    fn compile_at(value: &Value, depth: usize) -> Result<Self, String> {
        if depth >= MAX_DEPTH {
            return Err("schema nesting limit exceeded".into());
        }
        if let Some(allow) = value.as_bool() {
            return Ok(if allow { Self::Any } else { Self::Never });
        }
        let object = value
            .as_object()
            .ok_or("expected a schema object or boolean")?;
        if object.is_empty() {
            return Ok(Self::Any);
        }
        let mut rules = Constraints::default();
        for (key, value) in object {
            match key.as_str() {
                "type" => {
                    rules.types = if let Some(types) = value.as_array() {
                        if types.is_empty() {
                            return Err("type must contain at least one type".into());
                        }
                        types
                            .iter()
                            .try_fold(0, |bits, ty| Ok::<_, String>(bits | type_bit(ty)?))?
                    } else {
                        type_bit(value)?
                    };
                }
                "properties" => {
                    for (name, schema) in value.as_object().ok_or("properties must be an object")? {
                        rules.properties.push((
                            name.clone(),
                            Self::compile_at(schema, depth + 1)
                                .map_err(|e| format!("properties.{name}: {e}"))?,
                        ));
                    }
                    rules.properties.sort_unstable_by(|a, b| a.0.cmp(&b.0));
                }
                "required" => {
                    for name in value.as_array().ok_or("required must be an array")? {
                        let name = name.as_str().ok_or("required entries must be strings")?;
                        if !rules.required.insert(name.to_owned()) {
                            return Err(format!("duplicate required property {name:?}"));
                        }
                    }
                }
                "additionalProperties" => {
                    rules.additional = Self::compile_at(value, depth + 1)
                        .map_err(|e| format!("additionalProperties: {e}"))?
                }
                "items" => {
                    rules.items =
                        Self::compile_at(value, depth + 1).map_err(|e| format!("items: {e}"))?
                }
                "enum" => {
                    let values = value
                        .as_array()
                        .filter(|v| !v.is_empty())
                        .ok_or("enum must be a nonempty array")?;
                    rules.choices = Some(values.clone());
                }
                "const" => rules.constant = Some(value.clone()),
                "anyOf" | "oneOf" => {
                    let variants = value
                        .as_array()
                        .filter(|v| !v.is_empty())
                        .ok_or_else(|| format!("{key} must be a nonempty array"))?;
                    let compiled = variants
                        .iter()
                        .enumerate()
                        .map(|(i, v)| {
                            Self::compile_at(v, depth + 1).map_err(|e| format!("{key}[{i}]: {e}"))
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    if key == "anyOf" {
                        rules.any_of = compiled;
                    } else {
                        rules.one_of = compiled;
                    }
                }
                "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum" => {
                    let Value::Number(n) = value else {
                        return Err(format!("{key} must be a finite number"));
                    };
                    let bound = Bound {
                        value: Numeric::from_number(n),
                        exclusive: key.starts_with("exclusive"),
                    };
                    let lower = matches!(key.as_str(), "minimum" | "exclusiveMinimum");
                    let slot = if lower { &mut rules.minimum } else { &mut rules.maximum };
                    // Intersect inclusive and exclusive constraints in either key order.
                    if slot.is_none_or(|old| old.allows(bound.value, lower)) {
                        *slot = Some(bound);
                    }
                }
                "minLength" | "maxLength" => {
                    let bound = value
                        .as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .ok_or_else(|| format!("{key} must be a nonnegative integer"))?;
                    if key == "minLength" {
                        rules.min_length = bound;
                    } else {
                        rules.max_length = Some(bound);
                    }
                }
                "title" | "description" | "$comment" if value.is_string() => {}
                "default" => {}
                "examples" if value.is_array() => {}
                _ => return Err(format!("unsupported or malformed schema keyword {key:?}")),
            }
        }
        if matches!((rules.minimum, rules.maximum), (Some(min), Some(max)) if min.value.compare(max.value).is_gt()) {
            return Err("minimum exceeds maximum".into());
        }
        if rules.max_length.is_some_and(|max| rules.min_length > max) {
            return Err("minLength exceeds maxLength".into());
        }
        if matches!(rules.additional, Self::Never)
            && rules
                .required
                .iter()
                .any(|name| rules.property_index(name).is_err())
        {
            return Err("required property is forbidden by additionalProperties".into());
        }
        Ok(Self::Constraints(Box::new(rules)))
    }

    fn matches(&self, value: &Value) -> bool {
        match self {
            Self::Any => true,
            Self::Never => false,
            Self::Constraints(rules) => Self::match_constraints(rules, value),
        }
    }

    fn match_constraints(rules: &Constraints, value: &Value) -> bool {
        let ty = match value {
            Value::Object(_) => OBJECT,
            Value::Array(_) => ARRAY,
            Value::String(_) => STRING,
            Value::Bool(_) => BOOLEAN,
            Value::Null => NULL,
            Value::Number(n) => {
                if n.is_i64() || n.is_u64() || n.as_f64().is_some_and(|v| v.fract() == 0.0) {
                    INTEGER
                } else {
                    NUMBER
                }
            }
        };
        if rules.types & ty == 0
            || rules
                .constant
                .as_ref()
                .is_some_and(|v| !json_equal(v, value))
            || rules
                .choices
                .as_ref()
                .is_some_and(|vs| !vs.iter().any(|v| json_equal(v, value)))
        {
            return false;
        }
        let local = match value {
            Value::Object(entries) => {
                rules.required.iter().all(|name| entries.contains_key(name))
                    && entries
                        .iter()
                        .all(|(name, val)| rules.property(name).matches(val))
            }
            Value::Array(values) => values.iter().all(|value| rules.items.matches(value)),
            Value::String(s) => {
                let len = s.chars().count();
                len >= rules.min_length && rules.max_length.is_none_or(|max| len <= max)
            }
            Value::Number(n) => {
                let n = Numeric::from_number(n);
                rules.minimum.is_none_or(|min| min.allows(n, true))
                    && rules.maximum.is_none_or(|max| max.allows(n, false))
            }
            _ => true,
        };
        local
            && (rules.any_of.is_empty() || rules.any_of.iter().any(|s| s.matches(value)))
            && (rules.one_of.is_empty()
                || rules
                    .one_of
                    .iter()
                    .filter(|s| s.matches(value))
                    .take(2)
                    .count()
                    == 1)
    }

    fn viable(&self, parser: &JsonState<'_>, at: usize) -> bool {
        match self {
            Self::Any => true,
            Self::Never => false,
            Self::Constraints(rules) => Self::viable_constraints(rules, parser, at),
        }
    }

    fn viable_constraints(rules: &Constraints, parser: &JsonState<'_>, at: usize) -> bool {
        if Self::type_viable_rules(rules, parser, at)
            && rules
                .constant
                .as_ref()
                .is_none_or(|v| parser.matches_prefix(v, at))
            && rules
                .choices
                .as_ref()
                .is_none_or(|vs| vs.iter().any(|v| parser.matches_prefix(v, at)))
        {
            (rules.any_of.is_empty() || rules.any_of.iter().any(|s| s.viable(parser, at)))
                && (rules.one_of.is_empty() || rules.one_of.iter().any(|s| s.viable(parser, at)))
        } else {
            false
        }
    }

    fn type_viable_rules(rules: &Constraints, parser: &JsonState<'_>, at: usize) -> bool {
        match parser.frames.get(at) {
            Some(Frame::Object {
                entries,
                key,
                phase,
                member_rules,
            }) => {
                if rules.types & OBJECT == 0 {
                    return false;
                }
                let already_checked = member_rules.is_some_and(|checked| std::ptr::eq(checked, rules));
                if !already_checked && !entries.iter().all(|(k, v)| rules.property(k).matches(v)) {
                    return false;
                }
                if let Some(name) = key {
                    return rules.property(name).viable(parser, at + 1);
                }
                let restricted = matches!(rules.additional, Self::Never);
                let prefix = match &parser.lex {
                    Lex::String(s, true) if at + 1 == parser.frames.len() => Some(s),
                    _ => None,
                };
                if !restricted || (prefix.is_none() && *phase != Phase::Key) {
                    return true;
                }
                let available = |name: &String, s: &Schema| !matches!(s, Self::Never) && !entries.contains_key(name);
                let Some(prefix) = prefix else {
                    return rules.properties.iter().any(|(name, s)| available(name, s));
                };
                // In lexical order all names starting with the decoded text
                // are contiguous. An unfinished scalar/escape further narrows
                // that range but must not be used as literal key bytes.
                let text = prefix.text.as_str();
                let start = rules.properties.partition_point(|(name, _)| name.as_str() < text);
                for (name, s) in &rules.properties[start..] {
                    let Some(rest) = name.strip_prefix(text) else { break };
                    if prefix.tail_matches(rest) && available(name, s) {
                        return true;
                    }
                }
                false
            }
            Some(Frame::Array { entries, checked, phase }) => {
                if rules.types & ARRAY == 0 {
                    return false;
                }
                // Completed items are append-only. A speculative fork inherits
                // its parent's prefix length but never advances the parent's cursor.
                let item_schema = std::ptr::NonNull::from(&rules.items);
                let start = checked.get()
                    .filter(|(schema, _)| *schema == item_schema)
                    .map_or(0, |(_, len)| len);
                if !entries[start..].iter().all(|value| rules.items.matches(value)) {
                    return false;
                }
                checked.set(Some((item_schema, entries.len())));
                !phase.expects_value()
                    || rules.items.viable(parser, at + 1)
                    || (*phase == Phase::First
                        && parser.lex.is_idle()
                        && at + 1 == parser.frames.len())
            }
            None => match &parser.lex {
                Lex::String(s, false) => {
                    rules.types & STRING != 0
                        && rules.max_length.is_none_or(|max| {
                            s.len + usize::from(s.tail != StringTail::Normal) <= max
                        })
                }
                Lex::Number(text, _) => {
                    let negative = text.starts_with('-');
                    rules.types & (INTEGER | NUMBER) != 0
                        && !rules.maximum.is_some_and(|max| !negative && !max.allows(Numeric::Integer(0), false))
                        && !rules.minimum.is_some_and(|min| negative && !min.allows(Numeric::Integer(0), true))
                        && (rules.types & NUMBER != 0
                            || bounded_integer_prefix(text, rules.minimum, rules.maximum))
                }
                Lex::Literal(text, _) => {
                    rules.types & if *text == b"null" { NULL } else { BOOLEAN } != 0
                }
                _ => true,
            },
        }
    }
}

// For bounded integer schemas prefer decimal whole-number spellings. The
// interval test admits a prefix only when some append-only digit sequence
// intersects the schema's integer range.
fn bounded_integer_prefix(text: &str, min: Option<Bound>, max: Option<Bound>) -> bool {
    if min.is_none() && max.is_none() {
        return true;
    }
    let lower = min.map_or(i128::MIN, |v| v.integer_limit(true)).max(i64::MIN.into());
    let upper = max.map_or(i128::MAX, |v| v.integer_limit(false)).min(u64::MAX.into());
    if lower > upper {
        return false;
    }
    let (digits, low, high) = if let Some(digits) = text.strip_prefix('-') {
        (digits, (-upper).max(0), -lower)
    } else {
        (text, lower.max(0), upper)
    };
    if high < low {
        return false;
    }
    if digits.is_empty() {
        return true;
    }
    if digits == "0" {
        return low == 0;
    }
    let Ok(mut start) = digits.parse::<i128>() else {
        return false;
    };
    let mut end = start;
    while start <= high {
        if end >= low {
            return true;
        }
        start *= 10;
        end = end * 10 + 9;
    }
    false
}

impl Constraints {
    fn property_index(&self, name: &str) -> Result<usize, usize> {
        self.properties.binary_search_by(|(key, _)| key.as_str().cmp(name))
    }

    fn property(&self, name: &str) -> &Schema {
        match self.property_index(name) {
            Ok(i) => &self.properties[i].1,
            Err(_) => &self.additional,
        }
    }
}

fn json_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(a), Value::Number(b)) => {
            Numeric::from_number(a).compare(Numeric::from_number(b)).is_eq()
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| json_equal(x, y))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(key, x)| b.get(key).is_some_and(|y| json_equal(x, y)))
        }
        _ => a == b,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    First,
    Key,
    Colon,
    Value,
    After,
}

impl Phase {
    fn expects_value(self) -> bool {
        matches!(self, Self::First | Self::Value)
    }
}

#[derive(Clone)]
enum Frame<'a> {
    Object {
        // Every completed member has passed this particular schema's property rule.
        // Alternative schemas still have to inspect the entries themselves.
        member_rules: Option<&'a Constraints>,
        entries: Rc<Map<String, Value>>,
        key: Option<String>,
        phase: Phase,
    },
    Array {
        entries: Rc<Vec<Value>>,
        // Identity only (never dereferenced). JsonState borrows this immutable
        // schema tree for the entire lifetime of all its frames and forks.
        checked: Cell<Option<(std::ptr::NonNull<Schema>, usize)>>,
        phase: Phase,
    },
}

#[derive(Clone)]
enum Lex {
    Idle,
    String(JsonString, bool),
    Number(String, NumberState),
    Literal(&'static [u8], usize),
}

impl Lex {
    fn is_idle(&self) -> bool {
        matches!(self, Self::Idle)
    }
}

#[derive(Clone, Copy)]
enum NumberState {
    Sign,
    Zero,
    Int,
    Dot,
    Fraction,
    Exp,
    ExpSign,
    ExpDigits,
}

impl NumberState {
    fn next(self, byte: u8) -> Option<Self> {
        use NumberState::*;
        Some(match (self, byte) {
            (Sign, b'0') => Zero,
            (Sign, b'1'..=b'9') | (Int, b'0'..=b'9') => Int,
            (Zero | Int, b'.') => Dot,
            (Dot | Fraction, b'0'..=b'9') => Fraction,
            (Zero | Int | Fraction, b'e' | b'E') => Exp,
            (Exp, b'+' | b'-') => ExpSign,
            (Exp | ExpSign | ExpDigits, b'0'..=b'9') => ExpDigits,
            _ => return None,
        })
    }

    fn complete(self) -> bool {
        matches!(
            self,
            Self::Zero | Self::Int | Self::Fraction | Self::ExpDigits
        )
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StringTail {
    Normal,
    Escape,
    Hex { high: u16, value: u16, digits: u8 },
    LowSlash(u16),
    LowU(u16),
    Utf8 { bytes: [u8; 4], len: u8, total: u8 },
}

#[derive(Clone)]
struct JsonString {
    text: Rc<String>,
    len: usize,
    tail: StringTail,
}

impl JsonString {
    fn new() -> Self {
        Self {
            text: Rc::new(String::new()),
            len: 0,
            tail: StringTail::Normal,
        }
    }

    fn append(&mut self, ch: char) {
        Rc::make_mut(&mut self.text).push(ch);
        self.len += 1;
        self.tail = StringTail::Normal;
    }

    /// Returns true for a closing quote.
    fn push(&mut self, byte: u8) -> Result<bool, ()> {
        use StringTail::*;
        match self.tail {
            Normal => match byte {
                b'"' => return Ok(true),
                b'\\' => self.tail = Escape,
                0..=31 => return Err(()),
                32..=127 => self.append(char::from(byte)),
                0xc2..=0xf4 => {
                    let total = if byte < 0xe0 {
                        2
                    } else if byte < 0xf0 {
                        3
                    } else {
                        4
                    };
                    self.tail = Utf8 {
                        bytes: [byte, 0, 0, 0],
                        len: 1,
                        total,
                    };
                }
                _ => return Err(()),
            },
            Utf8 {
                mut bytes,
                len,
                total,
            } => {
                bytes[usize::from(len)] = byte;
                let len = len + 1;
                match std::str::from_utf8(&bytes[..usize::from(len)]) {
                    Ok(s) if len == total => self.append(s.chars().next().ok_or(())?),
                    Err(e) if len < total && e.error_len().is_none() => {
                        self.tail = Utf8 { bytes, len, total }
                    }
                    _ => return Err(()),
                }
            }
            Escape => match byte {
                b'"' | b'\\' | b'/' => self.append(char::from(byte)),
                b'b' => self.append('\u{0008}'),
                b'f' => self.append('\u{000c}'),
                b'n' => self.append('\n'),
                b'r' => self.append('\r'),
                b't' => self.append('\t'),
                b'u' => {
                    self.tail = Hex {
                        high: 0,
                        value: 0,
                        digits: 0,
                    }
                }
                _ => return Err(()),
            },
            Hex {
                high,
                value,
                digits,
            } => {
                let nibble = char::from(byte).to_digit(16).ok_or(())? as u16;
                let value = value * 16 + nibble;
                let digits = digits + 1;
                if digits < 4 {
                    self.tail = Hex {
                        high,
                        value,
                        digits,
                    };
                } else if high != 0 {
                    if !(0xdc00..=0xdfff).contains(&value) {
                        return Err(());
                    }
                    let scalar =
                        0x10000 + (u32::from(high - 0xd800) << 10) + u32::from(value - 0xdc00);
                    self.append(char::from_u32(scalar).ok_or(())?);
                } else if (0xd800..=0xdbff).contains(&value) {
                    self.tail = LowSlash(value);
                } else {
                    self.append(char::from_u32(u32::from(value)).ok_or(())?);
                }
            }
            LowSlash(high) if byte == b'\\' => self.tail = LowU(high),
            LowU(high) if byte == b'u' => {
                self.tail = Hex {
                    high,
                    value: 0,
                    digits: 0,
                }
            }
            _ => return Err(()),
        }
        Ok(false)
    }

    fn is_prefix_of(&self, target: &str) -> bool {
        target.strip_prefix(self.text.as_str()).is_some_and(|rest| self.tail_matches(rest))
    }

    fn tail_matches(&self, rest: &str) -> bool {
        if self.tail == StringTail::Normal {
            return true;
        }
        let Some(next) = rest.chars().next() else {
            return false;
        };
        let mut utf8 = [0; 4];
        let mut utf16 = [0; 2];
        let code_units = next.encode_utf16(&mut utf16);
        match self.tail {
            StringTail::Normal => true,
            StringTail::Utf8 { bytes, len, .. } => next
                .encode_utf8(&mut utf8)
                .as_bytes()
                .starts_with(&bytes[..len as usize]),
            StringTail::Escape => true,
            StringTail::Hex {
                high,
                value,
                digits,
            } => {
                let unit = if high == 0 {
                    code_units[0]
                } else if code_units.len() == 2 && code_units[0] == high {
                    code_units[1]
                } else {
                    return false;
                };
                u32::from(unit) >> (4 * (4 - digits)) == u32::from(value)
            }
            StringTail::LowSlash(high) | StringTail::LowU(high) => {
                code_units.len() == 2 && code_units[0] == high
            }
        }
    }
}

#[derive(Clone, Copy)]
enum SchemaRoot<'a> {
    Schema(&'a Schema),
    Constraints(&'a Constraints),
}

impl SchemaRoot<'_> {
    fn matches(self, value: &Value) -> bool {
        match self {
            Self::Schema(schema) => schema.matches(value),
            Self::Constraints(rules) => Schema::match_constraints(rules, value),
        }
    }

    fn viable(self, parser: &JsonState<'_>, at: usize) -> bool {
        match self {
            Self::Schema(schema) => schema.viable(parser, at),
            Self::Constraints(rules) => Schema::viable_constraints(rules, parser, at),
        }
    }

    fn string_limit(self, state: &JsonState<'_>, at: usize) -> Option<usize> {
        match self {
            Self::Schema(schema) => schema.string_limit(state, at),
            Self::Constraints(rules) => Schema::string_limit_constraints(rules, state, at),
        }
    }
}

#[derive(Clone)]
pub struct JsonState<'a> {
    schema: SchemaRoot<'a>,
    frames: Vec<Frame<'a>>,
    lex: Lex,
    root: Option<Rc<Value>>,
}

impl<'a> JsonState<'a> {
    pub fn new(schema: &'a Schema) -> Self {
        Self::from_root(SchemaRoot::Schema(schema))
    }

    fn from_constraints(constraints: &'a Constraints) -> Self {
        Self::from_root(SchemaRoot::Constraints(constraints))
    }

    fn from_root(schema: SchemaRoot<'a>) -> Self {
        Self {
            schema,
            frames: Vec::new(),
            lex: Lex::Idle,
            root: None,
        }
    }

    pub fn complete(&self) -> bool {
        self.root.is_some()
    }

    pub fn can_finish(&self) -> bool {
        if self.complete() {
            return true;
        }
        matches!(&self.lex, Lex::Number(text, state) if self.frames.is_empty()
            && state.complete()
            && serde_json::from_str::<Value>(text).is_ok_and(|value| self.schema.matches(&value)))
    }

    fn viable(&self) -> bool {
        if let Some(value) = &self.root {
            return self.schema.matches(value);
        }
        self.schema.viable(self, 0)
    }

    pub fn advance(&self, bytes: &[u8]) -> Option<Self> {
        let mut next = self.clone();
        for &byte in bytes {
            next.push(byte).ok()?;
        }
        next.viable().then_some(next)
    }

    fn matches_prefix(&self, value: &Value, at: usize) -> bool {
        match self.frames.get(at) {
            Some(Frame::Object {
                entries,
                key,
                phase,
                ..
            }) => {
                let Some(want) = value.as_object() else {
                    return false;
                };
                if !entries
                    .iter()
                    .all(|(name, v)| want.get(name).is_some_and(|w| json_equal(w, v)))
                {
                    return false;
                }
                if let Some(key) = key {
                    return want
                        .get(key)
                        .is_some_and(|child| self.matches_prefix(child, at + 1));
                }
                match &self.lex {
                    Lex::String(s, true) if at + 1 == self.frames.len() => want
                        .keys()
                        .any(|key| !entries.contains_key(key) && s.is_prefix_of(key)),
                    _ => *phase != Phase::Key || entries.len() < want.len(),
                }
            }
            Some(Frame::Array { entries, phase, .. }) => {
                let Some(want) = value.as_array() else {
                    return false;
                };
                if entries.len() > want.len()
                    || !entries.iter().zip(want).all(|(v, w)| json_equal(v, w))
                {
                    return false;
                }
                if *phase == Phase::Value || at + 1 < self.frames.len() || !self.lex.is_idle() {
                    return want
                        .get(entries.len())
                        .is_some_and(|child| self.matches_prefix(child, at + 1));
                }
                true
            }
            None => match &self.lex {
                Lex::String(s, false) => value.as_str().is_some_and(|want| s.is_prefix_of(want)),
                Lex::Number(text, _) => {
                    value.is_number()
                        && (value.to_string().starts_with(text)
                            || serde_json::from_str::<Value>(text)
                                .is_ok_and(|got| json_equal(&got, value)))
                }
                Lex::Literal(text, _) => match value {
                    Value::Null => *text == b"null",
                    Value::Bool(true) => *text == b"true",
                    Value::Bool(false) => *text == b"false",
                    _ => false,
                },
                _ => true,
            },
        }
    }

    fn push(&mut self, byte: u8) -> Result<(), ()> {
        match &mut self.lex {
            Lex::String(s, key) => {
                if s.push(byte)? {
                    let text = std::mem::take(Rc::make_mut(&mut s.text));
                    let is_key = *key;
                    self.lex = Lex::Idle;
                    if is_key {
                        let Some(Frame::Object {
                            entries,
                            key,
                            phase,
                            ..
                        }) = self.frames.last_mut()
                        else {
                            return Err(());
                        };
                        if entries.contains_key(&text) {
                            return Err(());
                        }
                        *key = Some(text);
                        *phase = Phase::Colon;
                    } else {
                        self.value(Value::String(text))?;
                    }
                }
                return Ok(());
            }
            Lex::Number(text, state) => {
                if let Some(next) = state.next(byte) {
                    text.push(char::from(byte));
                    *state = next;
                    return Ok(());
                }
                if !state.complete()
                    || !matches!(byte, b',' | b']' | b'}' | b' ' | b'\t' | b'\r' | b'\n')
                {
                    return Err(());
                }
                let value = serde_json::from_str(text).map_err(|_| ())?;
                self.lex = Lex::Idle;
                self.value(value)?;
            }
            Lex::Literal(text, pos) => {
                if text[*pos] != byte {
                    return Err(());
                }
                *pos += 1;
                if *pos == text.len() {
                    let value = if *text == b"null" {
                        Value::Null
                    } else {
                        Value::Bool(*text == b"true")
                    };
                    self.lex = Lex::Idle;
                    self.value(value)?;
                }
                return Ok(());
            }
            Lex::Idle => {}
        }

        if matches!(byte, b' ' | b'\t' | b'\r' | b'\n') {
            return Ok(());
        }
        match self.frames.last_mut() {
            Some(Frame::Object { phase, .. }) => match (*phase, byte) {
                (Phase::First | Phase::After, b'}') => self.close(),
                (Phase::After, b',') => {
                    *phase = Phase::Key;
                    Ok(())
                }
                (Phase::First | Phase::Key, b'"') => {
                    self.lex = Lex::String(JsonString::new(), true);
                    Ok(())
                }
                (Phase::Colon, b':') => {
                    *phase = Phase::Value;
                    Ok(())
                }
                (Phase::Value, _) => self.start_value(byte),
                _ => Err(()),
            },
            Some(Frame::Array { phase, .. }) => match (*phase, byte) {
                (Phase::First | Phase::After, b']') => self.close(),
                (Phase::After, b',') => {
                    *phase = Phase::Value;
                    Ok(())
                }
                (Phase::First | Phase::Value, _) => {
                    *phase = Phase::Value;
                    self.start_value(byte)
                }
                _ => Err(()),
            },
            None if self.root.is_none() => self.start_value(byte),
            None => Err(()),
        }
    }

    /// Follow only unconditional property/item rules, never a union branch.
    fn object_member_rules(&self) -> Option<&'a Constraints> {
        enum Cursor<'a> {
            Schema(&'a Schema),
            Rules(&'a Constraints),
        }
        let mut cursor = match self.schema {
            SchemaRoot::Schema(schema) => Cursor::Schema(schema),
            SchemaRoot::Constraints(rules) => Cursor::Rules(rules),
        };
        for frame in &self.frames {
            let rules = match cursor {
                Cursor::Schema(Schema::Constraints(rules)) => rules.as_ref(),
                Cursor::Rules(rules) => rules,
                Cursor::Schema(_) => return None,
            };
            cursor = match frame {
                Frame::Object { key, .. } => Cursor::Schema(rules.property(key.as_deref()?)),
                Frame::Array { .. } => Cursor::Schema(&rules.items),
            };
        }
        match cursor {
            Cursor::Schema(Schema::Constraints(rules)) => Some(rules.as_ref()),
            Cursor::Rules(rules) => Some(rules),
            Cursor::Schema(_) => None,
        }
    }

    fn start_value(&mut self, byte: u8) -> Result<(), ()> {
        if self.frames.len() >= MAX_DEPTH {
            return Err(());
        }
        match byte {
            b'{' => self.frames.push(Frame::Object {
                member_rules: self.object_member_rules(),
                entries: Rc::default(),
                key: None,
                phase: Phase::First,
            }),
            b'[' => self.frames.push(Frame::Array {
                entries: Rc::default(),
                checked: Cell::new(None),
                phase: Phase::First,
            }),
            b'"' => self.lex = Lex::String(JsonString::new(), false),
            b't' => self.lex = Lex::Literal(b"true", 1),
            b'f' => self.lex = Lex::Literal(b"false", 1),
            b'n' => self.lex = Lex::Literal(b"null", 1),
            b'-' => self.lex = Lex::Number("-".into(), NumberState::Sign),
            b'0' => self.lex = Lex::Number("0".into(), NumberState::Zero),
            b'1'..=b'9' => self.lex = Lex::Number(char::from(byte).to_string(), NumberState::Int),
            _ => return Err(()),
        }
        Ok(())
    }

    fn close(&mut self) -> Result<(), ()> {
        match self.frames.pop().ok_or(())? {
            Frame::Object { entries, .. } => {
                self.value(Value::Object(Rc::unwrap_or_clone(entries)))
            }
            Frame::Array { entries, .. } => self.value(Value::Array(Rc::unwrap_or_clone(entries))),
        }
    }

    fn value(&mut self, value: Value) -> Result<(), ()> {
        match self.frames.last_mut() {
            Some(Frame::Object {
                entries,
                key,
                phase,
                member_rules,
            }) if *phase == Phase::Value => {
                let name = key.take().ok_or(())?;
                if member_rules.is_some_and(|rules| !rules.property(&name).matches(&value)) {
                    return Err(());
                }
                Rc::make_mut(entries).insert(name, value);
                *phase = Phase::After;
            }
            Some(Frame::Array { entries, phase, .. }) if *phase == Phase::Value => {
                Rc::make_mut(entries).push(value);
                *phase = Phase::After;
            }
            None if self.root.is_none() => self.root = Some(Rc::new(value)),
            _ => return Err(()),
        }
        Ok(())
    }
}

#[derive(Default)]
struct TrieNode {
    children: Vec<(u8, usize)>,
    tokens: Vec<u32>,
}

struct TokenTrie(Vec<TrieNode>);

impl TokenTrie {
    fn new() -> Self {
        Self(vec![TrieNode::default()])
    }

    fn insert(&mut self, bytes: &[u8], token: u32) {
        let mut index = 0;
        for &byte in bytes {
            index = match self.0[index]
                .children
                .binary_search_by_key(&byte, |&(key, _)| key)
            {
                Ok(i) => self.0[index].children[i].1,
                Err(i) => {
                    let child = self.0.len();
                    self.0.push(TrieNode::default());
                    self.0[index].children.insert(i, (byte, child));
                    child
                }
            };
        }
        self.0[index].tokens.push(token);
    }

    fn allow(&self, index: usize, state: &JsonState<'_>, logits: &[f32], masked: &mut [f32]) {
        let node = &self.0[index];
        if !node.tokens.is_empty() && state.viable() {
            for &token in &node.tokens {
                let token = token as usize;
                if token < masked.len() {
                    masked[token] = logits[token];
                }
            }
        }
        for &(byte, child) in &node.children {
            let mut next = state.clone();
            // Check viability at complete token boundaries. Some partial numbers
            // can only be evaluated once their last byte is known.
            if next.push(byte).is_ok() {
                self.allow(child, &next, logits, masked);
            }
        }
    }
}

/// Raw pieces of a ByteLevel BPE vocabulary. Decoding a single token through the
/// tokenizer would replace partial UTF-8 sequences and lose their original bytes.
pub struct TokenVocabulary {
    pieces: Vec<Option<Box<[u8]>>>,
    // Unicode scalar count by token ID; zero for pieces needing the grammar.
    plain_chars: Vec<usize>,
    plain: TokenTrie,
    syntax: TokenTrie,
    is_qwen4: bool,
}

impl TokenVocabulary {
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let compat = dir.join("tokenizer-compat/tokenizer.json");
        let path = if compat.is_file() {
            compat
        } else {
            dir.join("tokenizer.json")
        };
        if !path.is_file() && dir.join("tiktoken.model").is_file() {
            let mut pieces: Vec<_> = crate::qwen4_shortlist::tiktoken_pieces(dir)?
                .into_iter()
                .map(|piece| Some(piece.into_boxed_slice()))
                .collect();
            pieces.resize_with(QWEN4_VOCAB_SIZE, || None);
            let mut vocabulary = Self::new(pieces);
            vocabulary.is_qwen4 = true;
            return Ok(vocabulary);
        }
        if !path.is_file() && dir.join("tekken.json").is_file() {
            let tok = crate::tekken::TekkenTokenizer::from_dir(dir)?;
            return Self::from_tekken(&tok);
        }
        let bytes = std::fs::read(&path).map_err(|error| format!("{}: {error}", path.display()))?;
        let json = serde_json::from_slice(&bytes)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        Self::from_json(&json)
    }

    /// Build raw Tekken pieces. Special IDs stay non-text, matching Qwen4 / Muse.
    pub fn from_tekken(tok: &crate::tekken::TekkenTokenizer) -> Result<Self, String> {
        let mut pieces = Vec::with_capacity(tok.vocab_size());
        for id in 0..tok.vocab_size() {
            let id = u32::try_from(id).map_err(|_| "Tekken token id exceeds u32".to_string())?;
            if tok.is_special_id(id) {
                pieces.push(None);
                continue;
            }
            let bytes = tok.token_bytes(id)?;
            pieces.push((!bytes.is_empty()).then(|| bytes.to_vec().into_boxed_slice()));
        }
        Ok(Self::new(pieces))
    }

    fn from_json(json: &Value) -> Result<Self, String> {
        if json["decoder"]["type"] != "ByteLevel" || json["model"]["type"] != "BPE" {
            return Err("structured decoding requires a ByteLevel BPE tokenizer".into());
        }
        let vocab = json["model"]["vocab"]
            .as_object()
            .ok_or("missing tokenizer vocabulary")?;
        let ids = |value: &Value| {
            value
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or("invalid tokenizer vocabulary id")
        };
        let tokens = json["added_tokens"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or_default();
        // Match the Qwen4 tokenizer by its base vocabulary and protocol IDs.
        // Other ByteLevel models retain their individual AddedToken flags.
        let is_qwen4 = vocab.len() >= QWEN4_BASE_VOCAB_SIZE
            && [
                (THINK_OPEN_ID, "<think>"),
                (THINK_CLOSE_ID, "</think>"),
                (TOOL_OPEN_ID, "<tool_call>"),
            ]
            .into_iter()
            .all(|(id, spelling)| {
                vocab.get(spelling).is_some_and(|value| value == id)
                    || tokens
                        .iter()
                        .any(|token| token["id"] == id && token["content"] == spelling)
            });
        let mut added = BTreeMap::new();
        for token in tokens {
            let id = ids(&token["id"])?;
            let entry =
                if token["special"] == true || (is_qwen4 && id as usize >= QWEN4_BASE_VOCAB_SIZE) {
                    None
                } else {
                    Some(
                        token["content"]
                            .as_str()
                            .ok_or("missing added token content")?,
                    )
                };
            added.insert(id, entry);
        }
        let mut pieces = Vec::new();
        let alphabet = crate::tokenizer::byte_level_alphabet();
        let mut insert = |id: u32, bytes: Vec<u8>| -> Result<(), String> {
            let id = id as usize;
            if id >= vocab.len() + added.len() + 4096 {
                return Err("tokenizer vocabulary id is out of range".into());
            }
            if id >= pieces.len() {
                pieces.resize_with(id + 1, || None);
            }
            if !bytes.is_empty() {
                pieces[id] = Some(bytes.into_boxed_slice());
            }
            Ok(())
        };
        for (piece, id) in vocab {
            let id = ids(id)?;
            if added.contains_key(&id) || (is_qwen4 && id as usize >= QWEN4_BASE_VOCAB_SIZE) {
                continue;
            }
            let bytes = piece
                .chars()
                .map(|c| {
                    alphabet
                        .get(&c)
                        .copied()
                        .ok_or("invalid ByteLevel character")
                })
                .collect::<Result<Vec<_>, _>>()?;
            insert(id, bytes)?;
        }
        for (&id, &text) in &added {
            if let Some(text) = text {
                let bytes = text
                    .chars()
                    .map(|c| alphabet.get(&c).copied())
                    .collect::<Option<Vec<_>>>()
                    .unwrap_or_else(|| text.as_bytes().to_vec());
                insert(id, bytes)?;
            }
        }
        if is_qwen4 {
            pieces.resize_with(QWEN4_VOCAB_SIZE, || None);
        }
        let mut vocabulary = Self::new(pieces);
        vocabulary.is_qwen4 = is_qwen4;
        Ok(vocabulary)
    }

    fn new(pieces: Vec<Option<Box<[u8]>>>) -> Self {
        let mut plain_chars = vec![0; pieces.len()];
        let mut plain = TokenTrie::new();
        let mut syntax = TokenTrie::new();
        for (id, token) in pieces.iter().enumerate() {
            if let Some(piece) = token {
                let id = id as u32;
                if let Some(text) = std::str::from_utf8(piece).ok().filter(|s|
                    !s.is_empty() && s.bytes().all(|b| !matches!(b, 0..=31 | b'"' | b'\\'))
                ) {
                    plain_chars[id as usize] = text.chars().count();
                    plain.insert(piece, id);
                } else {
                    syntax.insert(piece, id);
                }
            }
        }
        Self {
            pieces,
            plain_chars,
            plain,
            syntax,
            is_qwen4: false,
        }
    }

    pub(crate) fn piece(&self, token: u32) -> Option<&[u8]> {
        self.pieces.get(token as usize)?.as_deref()
    }

    fn mask(&self, state: &JsonState<'_>, logits: &[f32], masked: &mut [f32]) {
        if let Some(remaining) = state.plain_string_budget() {
            for ((dst, &src), &chars) in masked.iter_mut().zip(logits).zip(&self.plain_chars) {
                if chars != 0 && chars <= remaining {
                    *dst = src;
                }
            }
        } else {
            self.plain.allow(0, state, logits, masked);
        }
        self.syntax.allow(0, state, logits, masked);
    }
}

impl JsonState<'_> {
    /// Only valid at a scalar boundary in a value string. Keys, escapes and
    /// value-dependent schemas still need the exact incremental parser.
    fn plain_string_budget(&self) -> Option<usize> {
        match &self.lex {
            Lex::String(s, false) if s.tail == StringTail::Normal =>
                self.schema.string_limit(self, 0)?.checked_sub(s.len),
            _ => None,
        }
    }
}

impl Schema {
    fn string_limit(&self, state: &JsonState<'_>, at: usize) -> Option<usize> {
        match self {
            Schema::Any => Some(usize::MAX),
            Schema::Never => None,
            Schema::Constraints(rules) => Self::string_limit_constraints(rules, state, at),
        }
    }

    fn string_limit_constraints(
        rules: &Constraints,
        state: &JsonState<'_>,
        at: usize,
    ) -> Option<usize> {
        if rules.constant.is_some()
            || rules.choices.is_some()
            || !rules.any_of.is_empty()
            || !rules.one_of.is_empty()
        {
            return None;
        }
        match state.frames.get(at) {
            Some(Frame::Object {
                key: Some(name), ..
            }) => rules.property(name).string_limit(state, at + 1),
            Some(Frame::Array { .. }) => rules.items.string_limit(state, at + 1),
            Some(_) => None,
            None => Some(rules.max_length.unwrap_or(usize::MAX)),
        }
    }
}

use crate::sampling::{sample_from_probs, Rng, SamplingParams, TokenHistory};

pub enum StructuredEvent {
    Reasoning(String),
    Content(String),
    Boundary,
    End,
}

/// Sampling state is scoped to a single completion, including its reasoning span.
pub struct StructuredSampler<'a> {
    state: JsonState<'a>,
    vocabulary: &'a TokenVocabulary,
    boundary: Option<u32>,
    reasoning_controls: &'a [u32],
    stop_ids: &'a [u32],
    /// Optional `[THINK]` that may open a reasoning span before JSON starts.
    think_open: Option<u32>,
    pending: Vec<u8>,
    masked: Vec<f32>,
    rng: Rng,
    /// Prompt and accepted tokens for repetition / presence penalties.
    history: TokenHistory,
}

impl<'a> StructuredSampler<'a> {
    /// Muse Glimmer: JSON starts immediately; `<|eot|>` (200008) and EOS stop the body.
    pub fn for_muse_glimmer(
        schema: &'a Schema,
        vocabulary: &'a TokenVocabulary,
        seed: Option<u64>,
    ) -> Self {
        const MUSE_STOP: [u32; 2] = [200001, 200008];
        Self::new(schema, vocabulary, None, &[], &MUSE_STOP, seed)
    }

    /// Start JSON immediately in off mode, or after Qwen4's closing think token.
    /// The JSON grammar accepts leading whitespace, including whitespace merged
    /// into the first JSON token.
    pub fn for_qwen4(
        schema: &'a Schema,
        vocabulary: &'a TokenVocabulary,
        effort: &str,
        seed: Option<u64>,
    ) -> Result<Self, String> {
        if !vocabulary.is_qwen4 {
            return Err("structured Qwen4 sampling requires a Qwen4 token vocabulary".into());
        }
        if !SUPPORTED_REASONING_EFFORTS.contains(&effort) {
            return Err(format!("unsupported Qwen4 reasoning effort: {effort:?}"));
        }
        let boundary = (effort != "off").then_some(THINK_CLOSE_ID);
        Ok(Self::new(
            schema,
            vocabulary,
            boundary,
            &[THINK_OPEN_ID],
            &EOS_TOKEN_IDS,
            seed,
        ))
    }

    /// NemoChonk: optional `[THINK]`…`[/THINK]` preamble, then JSON until `</s>`.
    /// `params` supplies the decode seed. Token choice still goes through
    /// [`SamplingParams::probs`], so `min_p` applies during structured generation.
    pub fn for_nemochonk(
        vocab: &'a TokenVocabulary,
        constraints: &'a Constraints,
        params: SamplingParams,
        allow_thinking: bool,
    ) -> Result<Self, String> {
        const NEMOCHONK_EOS: [u32; 1] = [2];
        const NEMOCHONK_THINK_OPEN: u32 = 34;
        Ok(Self {
            state: JsonState::from_constraints(constraints),
            vocabulary: vocab,
            boundary: None,
            reasoning_controls: &[],
            stop_ids: &NEMOCHONK_EOS,
            think_open: allow_thinking.then_some(NEMOCHONK_THINK_OPEN),
            pending: Vec::new(),
            masked: Vec::new(),
            rng: Rng::from_seed(params.seed),
            history: TokenHistory::default(),
        })
    }

    pub fn new(
        schema: &'a Schema,
        vocabulary: &'a TokenVocabulary,
        boundary: Option<u32>,
        reasoning_controls: &'a [u32],
        stop_ids: &'a [u32],
        seed: Option<u64>,
    ) -> Self {
        Self {
            state: JsonState::new(schema),
            vocabulary,
            boundary,
            reasoning_controls,
            stop_ids,
            think_open: None,
            pending: Vec::new(),
            masked: Vec::new(),
            rng: Rng::from_seed(seed),
            history: TokenHistory::default(),
        }
    }

    /// Penalty context (see [`SamplingParams::history`]); every accepted token is appended.
    pub fn set_history(&mut self, history: TokenHistory) {
        self.history = history;
    }

    pub fn complete(&self) -> bool {
        self.boundary.is_none() && self.state.can_finish()
    }

    pub fn closed(&self) -> bool {
        self.state.complete()
    }

    fn json_unstarted(&self) -> bool {
        self.state.frames.is_empty() && self.state.lex.is_idle() && self.state.root.is_none()
    }

    fn accepts(&self, token: u32, can_finish: bool, string_budget: Option<usize>) -> bool {
        if let Some(boundary) = self.boundary {
            token == boundary
                || self.reasoning_controls.contains(&token)
                || (!self.stop_ids.contains(&token) && self.vocabulary.piece(token).is_some())
        } else if self.stop_ids.contains(&token) {
            can_finish
        } else if self.think_open == Some(token) && self.json_unstarted() {
            true
        } else {
            self.vocabulary.piece(token).is_some_and(|bytes| {
                let chars = self.vocabulary.plain_chars[token as usize];
                match string_budget {
                    Some(remaining) if chars != 0 => chars <= remaining,
                    _ => self.state.advance(bytes).is_some(),
                }
            })
        }
    }

    /// Fast O(1)-token check whether an unconstrained GPU argmax token already obeys the
    /// active JSON grammar, avoiding a full-vocabulary CPU logit scan when true.
    pub fn allows(&self, token: u32) -> bool {
        let can_finish = self.boundary.is_none() && self.state.can_finish();
        self.accepts(token, can_finish, self.state.plain_string_budget())
    }

    pub(crate) fn fork(&self) -> Self {
        Self {
            state: self.state.clone(),
            vocabulary: self.vocabulary,
            boundary: self.boundary,
            reasoning_controls: self.reasoning_controls,
            stop_ids: self.stop_ids,
            think_open: self.think_open,
            pending: self.pending.clone(),
            masked: Vec::new(),
            rng: Rng::from_seed(Some(1)),
            history: self.history.clone(),
        }
    }

    /// Restricts a proposal distribution to the current grammar and renormalizes it.
    pub(crate) fn mask_proposal(&self, probs: &mut [f32]) -> bool {
        let can_finish = self.boundary.is_none() && self.state.can_finish();
        let string_budget = self.state.plain_string_budget();
        let mut total = 0.0f64;
        for (id, probability) in probs.iter_mut().enumerate() {
            if probability.is_finite() && *probability > 0.0
                && self.accepts(id as u32, can_finish, string_budget)
            {
                total += f64::from(*probability);
            } else {
                *probability = 0.0;
            }
        }
        if total == 0.0 {
            return false;
        }
        for probability in probs {
            *probability = (f64::from(*probability) / total) as f32;
        }
        true
    }

    pub fn next(
        &mut self,
        logits: &[f32],
        vocab_size: usize,
        params: &SamplingParams,
    ) -> Result<u32, String> {
        let logits = &logits[..logits.len().min(vocab_size)];
        let string_budget = self.state.plain_string_budget();
        let can_finish = self.boundary.is_none() && self.state.can_finish();
        let no_candidate = || "no finite logits satisfy the structured output grammar".to_string();
        if params.is_greedy() {
            // Equivalent to argmax after masking. Lower-scoring tokens cannot win,
            // so only evaluate a transition when it can change the argmax.
            let mut best = None::<(u32, f32)>;
            for (token, &score) in logits.iter().enumerate() {
                if score.is_finite()
                    && best.is_none_or(|(_, high)| score > high)
                    && self.accepts(token as u32, can_finish, string_budget)
                {
                    best = Some((token as u32, score));
                }
            }
            return best.map(|(token, _)| token).ok_or_else(no_candidate);
        }

        let probs = self.probabilities(logits, vocab_size, params)?;
        Ok(sample_from_probs(&probs, &mut self.rng))
    }

    pub(crate) fn probabilities(
        &mut self, logits: &[f32], vocab_size: usize, params: &SamplingParams,
    ) -> Result<Vec<f32>, String> {
        self.fill_mask(&logits[..logits.len().min(vocab_size)])?;
        Ok(params.probs(&self.masked, self.masked.len(), &self.history, &[]))
    }

    /// Copy the logits of allowed tokens to `masked`; the others are negative infinity.
    fn fill_mask(&mut self, logits: &[f32]) -> Result<(), String> {
        let can_finish = self.boundary.is_none() && self.state.can_finish();
        self.masked.resize(logits.len(), f32::NEG_INFINITY);
        self.masked.fill(f32::NEG_INFINITY);
        if self.boundary.is_some() {
            for (token, &score) in logits.iter().enumerate() {
                if self.accepts(token as u32, can_finish, None) {
                    self.masked[token] = score;
                }
            }
        } else {
            self.vocabulary.mask(&self.state, logits, &mut self.masked);
            if let Some(open) = self.think_open.filter(|_| self.json_unstarted()) {
                if let (Some(mask), Some(&score)) =
                    (self.masked.get_mut(open as usize), logits.get(open as usize))
                {
                    *mask = score;
                }
            }
            for &id in self.stop_ids {
                if let Some(mask) = self.masked.get_mut(id as usize) {
                    *mask = if can_finish {
                        logits[id as usize]
                    } else {
                        f32::NEG_INFINITY
                    };
                }
            }
        }
        // Filter after all grammar, boundary and stop overrides, before top-k.
        let mut any = false;
        for score in &mut self.masked {
            if score.is_finite() {
                any = true;
            } else {
                *score = f32::NEG_INFINITY;
            }
        }
        if !any {
            return Err("no finite logits satisfy the structured output grammar".into());
        }
        Ok(())
    }

    /// Set the logits of tokens that the grammar rejects to negative infinity.
    pub fn mask(&mut self, logits: &mut [f32]) -> Result<(), String> {
        self.fill_mask(logits)?;
        logits.copy_from_slice(&self.masked);
        Ok(())
    }

    pub fn accept(&mut self, token: u32) -> Result<StructuredEvent, String> {
        self.history.push(token);
        if self.boundary.is_none() && self.think_open == Some(token) && self.json_unstarted() {
            const NEMOCHONK_THINK_CLOSE: u32 = 35;
            self.think_open = None;
            self.boundary = Some(NEMOCHONK_THINK_CLOSE);
            self.pending.clear();
            return Ok(StructuredEvent::Boundary);
        }
        if let Some(boundary) = self.boundary {
            if token == boundary {
                self.boundary = None;
                self.pending.clear();
                return Ok(StructuredEvent::Boundary);
            }
            if self.reasoning_controls.contains(&token) {
                return Ok(StructuredEvent::Boundary);
            }
            let bytes = self
                .vocabulary
                .piece(token)
                .ok_or("missing reasoning token bytes")?;
            return Ok(StructuredEvent::Reasoning(self.decode_chunk(bytes, true)?));
        }
        if self.stop_ids.contains(&token) && self.state.can_finish() {
            return Ok(StructuredEvent::End);
        }
        let bytes = self
            .vocabulary
            .piece(token)
            .ok_or("missing structured token bytes")?;
        self.state = self
            .state
            .advance(bytes)
            .ok_or("sampled token violates structured output grammar")?;
        Ok(StructuredEvent::Content(self.decode_chunk(bytes, false)?))
    }

    fn decode_chunk(&mut self, bytes: &[u8], reasoning: bool) -> Result<String, String> {
        self.pending.extend_from_slice(bytes);
        let prefix = match std::str::from_utf8(&self.pending) {
            Ok(text) => {
                let text = text.to_owned();
                self.pending.clear();
                return Ok(text);
            }
            Err(err) if err.error_len().is_none() => err.valid_up_to(),
            Err(_) if reasoning => {
                let text = String::from_utf8_lossy(&self.pending).into_owned();
                self.pending.clear();
                return Ok(text);
            }
            Err(_) => return Err("structured token produced invalid UTF-8".into()),
        };
        let text = std::str::from_utf8(&self.pending[..prefix])
            .map_err(|e| e.to_string())?
            .to_owned();
        self.pending.drain(..prefix);
        Ok(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn feed<'a>(schema: &'a Schema, pieces: &[&[u8]]) -> Option<JsonState<'a>> {
        pieces
            .iter()
            .try_fold(JsonState::new(schema), |state, piece| state.advance(piece))
    }

    #[test]
    fn exact_integer_bounds_prefix_completion_and_choices() {
        for sign in [1_i64, -1] {
            let a = sign * (1_i64 << 53);
            let b = a + sign;
            for (want, other) in [(a, b), (b, a)] {
                for schema in [
                    json!({"type":"integer","minimum":want,"maximum":want}),
                    json!({"type":"integer","exclusiveMinimum":want-1,"exclusiveMaximum":want+1}),
                    json!({"const":want}),
                    json!({"enum":[want]}),
                ] {
                    let schema = Schema::compile(&schema).unwrap();
                    let text = want.to_string();
                    let (prefix, tail) = text.as_bytes().split_at(text.len() - 1);
                    let state = feed(&schema, &[prefix]).unwrap();
                    assert!(!state.can_finish());
                    assert!(state.advance(tail).unwrap().can_finish());
                    assert!(feed(&schema, &[other.to_string().as_bytes()]).is_none());
                    assert!(!schema.matches(&json!(other)));
                    assert_eq!(schema.matches(&json!(other as f64)), want == a);
                }
            }
            assert!(json_equal(&json!(a), &json!(a as f64)));
            assert!(!json_equal(&json!(b), &json!(a as f64)));
        }
        let max = u64::MAX;
        let schema = Schema::compile(&json!({"type":"integer","minimum":max})).unwrap();
        assert!(feed(&schema, &[max.to_string().as_bytes()]).unwrap().can_finish());
        assert!(!schema.matches(&json!(max - 1)));
    }

    #[test]
    fn finite_support_before_structured_top_k() {
        let vocab = vocabulary(&[b"x", b"1", b"2", b"3"]);
        let schema = Schema::compile(&json!({"type":"integer"})).unwrap();
        let mut sampler = StructuredSampler::new(&schema, &vocab, None, &[], &[], None);
        let params = SamplingParams { temperature: 0.7, top_k: 1, ..Default::default() };
        let scores = [100.0, f32::INFINITY, 2.0, f32::NAN];
        assert_eq!(sampler.next(&scores, 4, &params).unwrap(), 2);
        let mut masked = scores;
        sampler.mask(&mut masked).unwrap();
        assert_eq!(masked, [f32::NEG_INFINITY, f32::NEG_INFINITY, 2.0, f32::NEG_INFINITY]);
        masked[2] = f32::NEG_INFINITY;
        assert!(sampler.probabilities(&masked, 4, &params).unwrap_err().contains("no finite logits"));
    }

    #[test]
    fn json_object_transitions_and_incomplete_numbers() {
        let schema = Schema::object();
        let state = feed(
            &schema,
            &[
                b" \n{",
                b"\"x\": [-",
                b"1.",
                b"25e",
                b"+3",
                b",tr",
                b"ue,{}",
                b"]} ",
            ],
        )
        .unwrap();
        assert!(state.complete());
        assert!(state.advance(b"\r\n").is_some());
        assert!(state.advance(b"false").is_none());
        for malformed in [
            "[{}]",
            "{\"x\":01}",
            "{\"x\":1e}",
            "{\"x\":true,}",
            "{\"x\":[0,]}",
            "{\"x\":false,\"x\":true}",
            "{\"x\":NaN}",
            "{\"x\":1 2}",
            "{\"x\":\x01}",
        ] {
            assert!(
                feed(&schema, &[malformed.as_bytes()]).is_none(),
                "{malformed}"
            );
        }
        let int = Schema::compile(&json!({"type":"integer","minimum":10,"maximum":15})).unwrap();
        assert!(!feed(&int, &[b"1"]).unwrap().can_finish());
        assert!(feed(&int, &[b"1", b"2"]).unwrap().can_finish());
        assert!(feed(&int, &[b"12.5"]).is_none());
        assert!(feed(&int, &[b"0"]).is_none());
        assert!(feed(&int, &[b"16"]).is_none());
        assert!(feed(&int, &[b"-"]).is_none());
    }

    #[test]
    fn array_item_validation_is_local_to_each_fork_and_schema() {
        let integers = Schema::compile(&json!({"items":{"type":"integer"}})).unwrap();
        let parent = feed(&integers, &[b"[1,"]).unwrap();
        assert!(parent.advance(b"2,").is_some());
        assert!(parent.advance(b"false,").is_none());
        assert!(parent.advance(b"").is_some());

        let schema = Schema::compile(&json!({"type":"array","anyOf":[
            {"items":{"type":"integer","minimum":1}},
            {"items":{"type":"integer","maximum":1}}
        ]})).unwrap();
        let parent = feed(&schema, &[b"[1,1,"]).unwrap();
        let high = parent.advance(b"2,").unwrap();
        let low = parent.advance(b"0,").unwrap();

        assert!(high.advance(b"3]").unwrap().complete());
        assert!(low.advance(b"0]").unwrap().complete());
        assert!(high.advance(b"0,").is_none());
        assert!(low.advance(b"2,").is_none());
        // Several complete items may arrive in the same token; an invalid
        // middle item must not be hidden by a valid final item.
        assert!(parent.advance(b"2,0,1,").is_none());
        assert!(parent.advance(b"1]").unwrap().complete());
    }

    #[test]
    fn restricted_key_search_matches_linear_scan_at_each_byte() {
        let mut rule = json!({
            "additionalProperties": false,
            "properties":{"":true, "gone":true, "gone🦀":false, "gone🍌":true, "goneé":true, "z":true}
        });
        for i in 0..24 {
            rule["properties"][format!("field_{i}")] = json!(true);
        }
        let schema = Schema::compile(&rule).unwrap();
        let Schema::Constraints(rules) = &schema else { unreachable!() };
        for key in ["", "gone", "gone🍌", "gone🦀", r"gone\uD83C\uDF4C",
                    r"gone\uD83E\uDD80", r"gone\u00E9", r"gone\u0000", "goof", "a", "zz"] {
            let mut state = feed(&schema, &[br#"{"gone":0,""#]).unwrap();
            for byte in std::iter::once(None).chain(key.bytes().map(Some)) {
                if let Some(byte) = byte {
                    state.push(byte).unwrap();
                }
                let Lex::String(prefix, true) = &state.lex else { unreachable!() };
                let allowed = rules.properties.iter().any(|(k, s)| {
                    k != "gone" && !matches!(s, Schema::Never) && prefix.is_prefix_of(k)
                });
                assert_eq!(state.viable(), allowed, "key={key}, byte={byte:?}");
            }
        }
        // The only name in this range is already present; unlike "gone",
        // it has no unused extension that would keep the prefix viable.
        let used = feed(&schema, &[br#"{"z":0,""#]).unwrap();
        assert!(used.advance(b"z").is_none());
    }

    #[test]
    fn nested_constraints_prune_keys_types_and_closing_delimiters() {
        let schema = Schema::compile(&json!({
            "type":"object", "required":["answers"], "additionalProperties":false,
            "properties": {
                "answers": {"type":"array","items":{"type":"object","properties":{
                    "color":{"enum":["red","blue"]},
                    "rank":{"type":"integer","minimum":1,"maximum":3}
                },"required":["color","rank"],"additionalProperties":false}},
                "note":{"type":["string","null"],"minLength":1,"maxLength":2}
            }
        }))
        .unwrap();
        let start = feed(&schema, &[br#"{"answers":[{"#]).unwrap();
        for malformed in [
            br#""other"#.as_slice(),
            br#""color":"g"#,
            br#""rank":"x"#,
            br#""rank":4}"#,
            br#""color":"red"}"#,
        ] {
            assert!(start.advance(malformed).is_none(), "{malformed:?}");
        }
        let complete = start
            .advance(r#""rank":2,"color":"red"}],"note":"é🍌"}"#.as_bytes())
            .unwrap();
        assert!(complete.complete());
        assert!(feed(&schema, &[br#"{"answers":[],"note":""}"#]).is_none());
        assert!(feed(&schema, &[br#"{"answers":[],"note":null}"#])
            .unwrap()
            .complete());
        assert!(feed(&schema, &[br#"{"answers":[],"note":"abc"#]).is_none());
        assert!(feed(&schema, &[br#"{"answers":[],"note":"ab\u"#]).is_none());
        let extras =
            Schema::compile(&json!({"type":"object","additionalProperties":{"type":"boolean"}}))
                .unwrap();
        assert!(feed(&extras, &[br#"{"extra":"#, b"false}"])
            .unwrap()
            .complete());
        assert!(feed(&extras, &[br#"{"extra":1"#]).is_none());
    }

    #[test]
    fn literals_unions_and_numeric_keyword_errors() {
        let schema = Schema::compile(&json!({
            "type": "object",
            "anyOf": [{"required":["a"]}, {"required":["b"]}],
            "oneOf": [{"properties":{"a":{"const":12}},"required":["a"]},
                      {"properties":{"b":{"const":[true, "yes"]}},"required":["b"]}]
        }))
        .unwrap();
        assert!(feed(&schema, &[br#"{"a":"#, b"1", b"2}"])
            .unwrap()
            .complete());
        assert!(feed(&schema, &[br#"{"b":[tru"#, br#"e,"ye"#, br#"s"]}"#])
            .unwrap()
            .complete());
        assert!(feed(&schema, &[br#"{"a":3}"#]).is_none());
        let constant = Schema::compile(&json!({"const":12})).unwrap();
        assert!(feed(&constant, &[b"3"]).is_none());
        assert!(feed(&schema, &[br#"{"a":12,"b":[true,"yes"]}"#]).is_none());
        assert!(feed(&schema, &[b"{}"]).is_none());
        for malformed in [
            json!({"$ref":"#/$defs/x"}),
            json!({"items":[]}),
            json!({"type":[]}),
            json!({"type":"date"}),
            json!({"required":["x","x"]}),
            json!({"required":[1]}),
            json!({"additionalProperties":1}),
            json!({"anyOf":[]}),
            json!({"oneOf":[42]}),
            json!({"minLength":-1}),
            json!({"maxLength":1,"minLength":2}),
            json!({"minimum":"1"}),
            json!({"minimum":3,"maximum":2}),
            json!({"enum":[]}),
        ] {
            assert!(Schema::compile(&malformed).is_err(), "{malformed}");
        }
    }

    #[test]
    fn unicode_and_surrogate_pairs_work_across_token_boundaries() {
        let schema = Schema::compile(&json!({"const":"🍌"})).unwrap();
        assert!(
            feed(&schema, &[b"\"", &[0xf0, 0x9f], &[0x8d], &[0x8c, b'"']])
                .unwrap()
                .complete()
        );
        assert!(feed(&schema, &[br#""\uD8"#, br#"3C\"#, br#"uDF4C""#])
            .unwrap()
            .complete());
        assert!(feed(&schema, &[br#""\uD83C\uDF4D""#]).is_none());
        assert!(feed(&schema, &[b"\"", &[0xf0, 0x80]]).is_none());
        assert!(feed(&schema, &[br#""\uDFFF""#]).is_none());
        assert!(feed(&schema, &[br#""\uD83C""#]).is_none());
    }

    fn vocabulary(pieces: &[&[u8]]) -> TokenVocabulary {
        TokenVocabulary::new(
            pieces
                .iter()
                .map(|piece| (!piece.is_empty()).then(|| Box::<[u8]>::from(*piece)))
                .collect(),
        )
    }

    #[test]
    fn bounded_plain_string_mask_matches_token_transitions() {
        let schema = Schema::compile(&json!({"properties":{"words":{"type":"array","items":{
            "type":"string", "minLength":1, "maxLength":3
        }}}})).unwrap();
        let vocab = vocabulary(&[b"x", "🍌".as_bytes(), "aé".as_bytes(), b"three", b"\"",
                                 b"\\n", &[0xf0], &[0x8d], br#"","next"#, &[0x9f, 0x8d, 0x8c]]);
        let logits: Vec<_> = (0..vocab.pieces.len()).map(|i| i as f32).collect();
        let check = |schema: &Schema, prefix: &[u8]| {
            let mut sampler = StructuredSampler::new(schema, &vocab, None, &[], &[], None);
            sampler.state = feed(schema, &[prefix]).unwrap();
            let mut masked = vec![f32::NEG_INFINITY; logits.len()];
            vocab.mask(&sampler.state, &logits, &mut masked);
            for (id, &score) in masked.iter().enumerate() {
                let id = id as u32;
                let allowed = sampler.state.advance(vocab.piece(id).unwrap()).is_some();
                assert_eq!(score.is_finite(), allowed, "prefix={prefix:?}, id={id}");
                assert_eq!(sampler.allows(id), allowed, "prefix={prefix:?}, id={id}");
            }
        };
        for prefix in [r#"{"words":[""#, r#"{"words":["é"#, r#"{"words":["a🍌"#,
                       r#"{"words":["abc"#, r#"{"words":["abc","z"#, r#"{"words":["\"#] {
            check(&schema, prefix.as_bytes());
        }
        check(&schema, b"{\"words\":[\"\xf0");
        for rule in [json!({"const":{"x":"x"}}), json!({"enum":[{"x":"x"}]}),
                     json!({"anyOf":[{"properties":{"x":{"const":"x"}}}]}),
                     json!({"oneOf":[{"properties":{"x":{"const":"x"}}}]}),
                     json!({"properties":{"x":{"maxLength":2}},"additionalProperties":false})] {
            let schema = Schema::compile(&rule).unwrap();
            check(&schema, br#"{"x":""#);
            check(&schema, br#"{"x"#);
        }
    }

    #[test]
    fn token_mask_and_greedy_share_grammar() {
        let schema = Schema::compile(&json!({"properties":{"a":{"const":true}},"required":["a"],"additionalProperties":false})).unwrap();
        let vocab = vocabulary(&[
            b"no",
            br#"{"a":"#,
            b"true}",
            b"false}",
            b"",
            b"{",
            b" ",
            b"0",
            b"{}",
        ]);
        let mut sampler = StructuredSampler::new(&schema, &vocab, None, &[], &[4], Some(11));
        let scores = [20.0, 1.0, 2.0, 30.0, 100.0, -20.0, -21.0, -30.0, 22.0];
        let sampling = SamplingParams {
            temperature: 0.7,
            top_p: 0.01,
            ..Default::default()
        };
        assert_eq!(sampler.next(&scores, scores.len(), &sampling).unwrap(), 1);
        assert_eq!(
            sampler
                .next(&scores, scores.len(), &SamplingParams::default())
                .unwrap(),
            1
        );
        assert!(
            matches!(sampler.accept(1).unwrap(), StructuredEvent::Content(s) if s == r#"{"a":"#)
        );
        assert_eq!(sampler.next(&scores, scores.len(), &sampling).unwrap(), 2);
        assert!(matches!(sampler.accept(2).unwrap(), StructuredEvent::Content(s) if s == "true}"));
        assert!(sampler.closed());
        assert!(matches!(sampler.accept(4).unwrap(), StructuredEvent::End));
    }

    #[test]
    fn speculative_rows_equal_incremental_greedy_at_mismatch_bonus_and_close() {
        use crate::{dspark::select_structured_rows, sampling::Rng};

        let schema = Schema::object();
        let vocab = vocabulary(&[b"{", br#""x":"#, b"true", b"}", b"false", b" "]);
        let scores = [
            [0., 6., 2., 0., 0., 1.],
            [0., 0., 6., 1., 4., 0.],
            [0., 0., 2., 6., 0., 1.],
        ];
        let sampling = SamplingParams::default();
        for (draft, expected, accepted, examined, closed) in [
            (&[0, 1, 4][..], &[1, 2][..], 1, 2, false),
            (&[0, 1, 2][..], &[1, 2, 3][..], 2, 2, true),
            (&[0, 1, 2, 3][..], &[1, 2, 3][..], 3, 3, true),
        ] {
            let mut sampler = StructuredSampler::new(&schema, &vocab, None, &[], &[], None);
            sampler.accept(0).unwrap();
            let mut incremental = sampler.fork();
            let mut output = Vec::new();
            let (tokens, n, checked, stopped) = select_structured_rows(
                &mut sampler, &sampling, 6, draft, &[], &[], 4, |i| &scores[i],
                &mut Rng::from_seed(Some(1)), &Default::default(), &mut |_| true,
            ).unwrap();
            for (i, &token) in tokens.iter().enumerate() {
                let next = incremental.next(&scores[i], 6, &sampling).unwrap();
                assert_eq!(next, token);
                if let StructuredEvent::Content(piece) = incremental.accept(next).unwrap() {
                    output.push(piece);
                }
            }
            assert_eq!(tokens, expected);
            assert_eq!((n, checked, stopped), (accepted, examined, closed));
            assert_eq!(sampler.closed(), incremental.closed());
            if closed {
                assert_eq!(output.concat(), r#""x":true}"#);
            }
        }
    }

    #[test]
    fn speculative_sample_masks_proposals_and_samples_the_residual() {
        use crate::{dspark::select_structured_rows, sampling::Rng};

        let schema = Schema::object();
        let vocab = vocabulary(&[br#"{"x":"#, b"true}", b"false}", b"invalid"]);
        let mut sampler = StructuredSampler::new(&schema, &vocab, None, &[], &[], None);
        sampler.accept(0).unwrap();
        let mut proposal = vec![0.0, 0.0, 0.25, 0.75];
        assert!(sampler.fork().mask_proposal(&mut proposal));
        assert_eq!(proposal, [0.0, 0.0, 1.0, 0.0]);
        let sampling = SamplingParams { temperature: 0.7, top_p: 0.1, ..Default::default() };
        let logits = [-10.0, 5.0, 1.0, 500.0];
        let (tokens, accepted, examined, stopped) = select_structured_rows(
            &mut sampler, &sampling, 4, &[0, 2], &[], &[proposal], 2, |_| &logits,
            &mut Rng::from_seed(Some(1)), &Default::default(), &mut |_| true,
        ).unwrap();
        assert_eq!(tokens, [1]);
        assert_eq!((accepted, examined, stopped), (0, 1, true));
    }

    #[test]
    fn reasoning_does_not_consume_json_state_and_utf8_is_streamed_once() {
        let schema = Schema::object();
        let vocab = vocabulary(&[
            b"think",
            b"",
            br#"{"q":""#,
            &[0xf0, 0x9f],
            &[0x8d, 0x8c, b'"', b'}'],
            b"",
        ]);
        let mut sampler = StructuredSampler::new(&schema, &vocab, Some(1), &[], &[5], None);
        let sampling = SamplingParams::default();
        assert_eq!(
            sampler
                .next(&[4.0, 3.0, 2.0, 1.0, 0.0, 5.0], 6, &sampling)
                .unwrap(),
            0
        );
        assert!(
            matches!(sampler.accept(0).unwrap(), StructuredEvent::Reasoning(s) if s == "think")
        );
        assert!(matches!(
            sampler.accept(1).unwrap(),
            StructuredEvent::Boundary
        ));
        assert_eq!(
            sampler
                .next(&[4.0, 3.0, 2.0, 1.0, 0.0, 5.0], 6, &sampling)
                .unwrap(),
            2
        );
        assert!(
            matches!(sampler.accept(2).unwrap(), StructuredEvent::Content(s) if s == "{\"q\":\"")
        );
        assert!(matches!(sampler.accept(3).unwrap(), StructuredEvent::Content(s) if s.is_empty()));
        assert!(matches!(sampler.accept(4).unwrap(), StructuredEvent::Content(s) if s == "🍌\"}"));
        assert!(sampler.complete());
    }

    #[test]
    fn bytelevel_vocabulary_keeps_raw_bytes_excludes_special_tokens() {
        let vocab = TokenVocabulary::from_json(&json!({
            "decoder":{"type":"ByteLevel"}, "model":{"type":"BPE","vocab":{"Ġ{":0,"Ã":1,"©":2,"<end>":3}},
            "added_tokens":[{"id":3,"content":"<end>","special":true}]
        })).unwrap();
        assert_eq!(vocab.piece(0), Some(b" {".as_slice()));
        assert_eq!(vocab.piece(1), Some([0xc3].as_slice()));
        assert_eq!(vocab.piece(2), Some([0xa9].as_slice()));
        assert_eq!(vocab.piece(3), None);
    }

    fn qwen4_structured_fixture() -> Option<(&'static Path, &'static TokenVocabulary)> {
        use std::sync::OnceLock;
        use std::time::Instant;
        static FIXTURE: OnceLock<Option<(std::path::PathBuf, TokenVocabulary)>> = OnceLock::new();
        let fixture = FIXTURE.get_or_init(|| {
            let configured = std::env::var_os("BARE_QWEN4_REFERENCE_DIR");
            let root = configured
                .as_deref()
                .map(Path::new)
                .unwrap_or_else(|| Path::new("/home/decapostos/Qwen4-35B-A3B"));
            if configured.is_none() && !root.is_dir() {
                eprintln!("set BARE_QWEN4_REFERENCE_DIR to run the real-vocabulary tests");
                return None;
            }
            let started = Instant::now();
            let vocabulary = TokenVocabulary::from_dir(root).unwrap();
            println!(
                "Structured Qwen4 vocabulary load: {:.3} ms",
                started.elapsed().as_secs_f64() * 1000.0
            );
            Some((root.to_owned(), vocabulary))
        });
        fixture
            .as_ref()
            .map(|(root, vocabulary)| (root.as_path(), vocabulary))
    }

    #[test]
    fn qwen4_structured_lifecycle_checks_full_vocab_and_both_eos() {
        use crate::qwen4_protocol::{Qwen4Tokenizer, TOOL_CLOSE_ID};

        let Some((root, vocabulary)) = qwen4_structured_fixture() else {
            return;
        };
        assert_eq!(vocabulary.pieces.len(), QWEN4_VOCAB_SIZE);
        assert!(vocabulary.pieces[QWEN4_BASE_VOCAB_SIZE..]
            .iter()
            .all(Option::is_none));
        let alternate = TokenVocabulary::from_dir(&root.join("tokenizer-compat")).unwrap();
        assert_eq!(vocabulary.pieces, alternate.pieces);

        let tokenizer = Qwen4Tokenizer::from_dir(root).unwrap();
        let literal = |text| tokenizer.tokenize_segment(text, false).unwrap();
        let schema = Schema::compile(&json!({
            "type":"object", "properties":{"result":{"type":"string","const":"雪"}},
            "required":["result"], "additionalProperties":false
        }))
        .unwrap();
        assert!(StructuredSampler::for_qwen4(&schema, vocabulary, "unknown", None).is_err());
        let prefix = literal("\n\n{\"result\":\"");
        let complete = literal("雪\"}");
        let invalid = literal("no\"}");
        let sampling = SamplingParams::default();
        let mut logits = vec![f32::NEG_INFINITY; QWEN4_VOCAB_SIZE];
        for effort in SUPPORTED_REASONING_EFFORTS {
            for eos in EOS_TOKEN_IDS {
                let mut sampler =
                    StructuredSampler::for_qwen4(&schema, vocabulary, effort, None).unwrap();
                assert!(!sampler.allows(eos));
                assert!(sampler.accept(eos).is_err());
                if effort != "off" {
                    assert!(matches!(
                        sampler.accept(THINK_OPEN_ID).unwrap(),
                        StructuredEvent::Boundary
                    ));
                    let mut reasoning = String::new();
                    for token in literal("Consider 中文\n") {
                        let StructuredEvent::Reasoning(text) = sampler.accept(token).unwrap()
                        else {
                            panic!("expected reasoning");
                        };
                        reasoning.push_str(&text);
                    }
                    assert_eq!(reasoning, "Consider 中文\n");
                    assert!(matches!(
                        sampler.accept(THINK_CLOSE_ID).unwrap(),
                        StructuredEvent::Boundary
                    ));
                }
                let mut content = String::new();
                for id in &prefix {
                    let StructuredEvent::Content(text) = sampler.accept(*id).unwrap() else {
                        panic!("expected leading whitespace or JSON");
                    };
                    content.push_str(&text);
                }
                for id in [
                    THINK_OPEN_ID,
                    THINK_CLOSE_ID,
                    TOOL_OPEN_ID,
                    TOOL_CLOSE_ID,
                    248060,
                    248077,
                    248319,
                    eos,
                ] {
                    assert!(!sampler.allows(id), "effort {effort}, token {id}");
                    assert!(sampler.accept(id).is_err());
                }
                let mut invalid_sampler = sampler.fork();
                assert!(invalid
                    .iter()
                    .any(|&id| invalid_sampler.accept(id).is_err()));
                let first = complete[0] as usize;
                logits[first] = 0.0;
                logits[248060] = 100.0;
                logits[eos as usize] = 100.0;
                let random = SamplingParams {
                    temperature: 1.0,
                    ..Default::default()
                };
                let probabilities = sampler
                    .probabilities(&logits, logits.len(), &random)
                    .unwrap();
                assert_eq!(probabilities[first], 1.0);
                assert_eq!(probabilities[248060], 0.0);
                assert_eq!(probabilities[eos as usize], 0.0);
                logits[first] = f32::NEG_INFINITY;
                logits[248060] = f32::NEG_INFINITY;
                for id in &complete {
                    assert!(sampler.allows(*id));
                    let StructuredEvent::Content(text) = sampler.accept(*id).unwrap() else {
                        panic!("expected JSON content");
                    };
                    content.push_str(&text);
                }
                assert_eq!(content, "\n\n{\"result\":\"雪\"}");
                assert!(sampler.complete());
                assert!(sampler.closed());
                logits[eos as usize] = 100.0;
                assert_eq!(sampler.next(&logits, logits.len(), &sampling).unwrap(), eos);
                assert!(matches!(sampler.accept(eos).unwrap(), StructuredEvent::End));
                logits[eos as usize] = f32::NEG_INFINITY;
            }
        }
    }

    #[test]
    fn qwen4_structured_full_vocab_mask_and_argmax_timing() {
        use std::hint::black_box;
        use std::time::{Duration, Instant};

        let Some((_, vocabulary)) = qwen4_structured_fixture() else {
            return;
        };
        let schema = Schema::compile(&json!({
            "type":"object", "properties":{"body":{"type":"string","maxLength":1024}},
            "required":["body"], "additionalProperties":false
        }))
        .unwrap();
        let mut sampler = StructuredSampler::for_qwen4(&schema, vocabulary, "off", None).unwrap();
        let mut logits = vec![0.0; QWEN4_VOCAB_SIZE];
        for (id, score) in logits.iter_mut().enumerate() {
            *score = ((id * 10) % 251) as f32;
        }
        logits[THINK_OPEN_ID as usize] = 1_000.0;
        let mut masked = vec![f32::NEG_INFINITY; logits.len()];
        let sampling = SamplingParams::default();
        let runs = 32;
        for (label, prefix) in [("root", &b""[..]), ("inside string", &br#"{"body":""#[..])] {
            sampler.state = feed(&schema, &[prefix]).unwrap();
            let mut mask_elapsed = Duration::ZERO;
            let mut fused_elapsed = Duration::ZERO;
            for _ in 0..runs {
                let started = Instant::now();
                masked.fill(f32::NEG_INFINITY);
                vocabulary.mask(&sampler.state, black_box(&logits), &mut masked);
                let best = masked
                    .iter()
                    .enumerate()
                    .rev()
                    .filter(|(_, score)| score.is_finite())
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map(|(id, _)| id as u32)
                    .unwrap();
                mask_elapsed += started.elapsed();
                let started = Instant::now();
                let greedy = sampler
                    .next(black_box(&logits), logits.len(), &sampling)
                    .unwrap();
                fused_elapsed += started.elapsed();
                assert_eq!(greedy, best);
                assert_ne!(greedy, THINK_OPEN_ID);
            }
            println!(
                "Structured Qwen4 {label} ({} logits, {runs} iterations): mask + argmax {:.3} ms, fused greedy {:.3} ms",
                logits.len(),
                (mask_elapsed / runs).as_secs_f64() * 1_000.0,
                (fused_elapsed / runs).as_secs_f64() * 1_000.0
            );
        }
    }

    #[test]
    fn object_members_are_checked_before_insertion_on_each_fork() {
        let schema = Schema::compile(&json!({"properties":{"rows":{"type":"array","items":{
            "type":"object","properties":{"label":{"const":"ok"}},
            "additionalProperties":{"type":"integer"}
        }}}})).unwrap();
        let parent = feed(&schema, &[br#"{"rows":[{"z":7,"a":"#]).unwrap();
        let mut bad = parent.clone();
        for &byte in b"fals" {
            bad.push(byte).unwrap();
        }
        assert!(bad.push(b'e').is_err());
        assert!(parent.advance(br#"1,"label":"ok"}]}"#).unwrap().complete());
        assert!(parent.advance(br#"1,"label":"no"}]}"#).is_none());
    }

    #[test]
    fn object_members_checked_for_one_schema_do_not_satisfy_another() {
        let schema = Schema::compile(&json!({"properties":{"row":{"type":"object","oneOf":[
            {"additionalProperties":{"type":"string"}},
            {"additionalProperties":{"type":"integer"}}
        ]}}})).unwrap();
        let parent = feed(&schema, &[br#"{"row":{"a":"#]).unwrap();
        let ints = parent.advance(br#"1,"b":"#).unwrap();
        let strings = parent.advance(br#""one","b":"#).unwrap();
        assert!(ints.advance(br#""two","#).is_none());
        assert!(strings.advance(b"2,").is_none());
        assert!(ints.advance(b"2}}").unwrap().complete());
        assert!(strings.advance(br#""two"}}"#).unwrap().complete());
    }

    fn synthetic_tekken_json(num_special: usize, vocab_size: usize) -> String {
        use base64::prelude::{Engine as _, BASE64_STANDARD};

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
            let bytes = [0xF0, (extra >> 8) as u8, extra as u8];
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

    fn tekken_dir(tag: &str, json: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "bare-tekken-{tag}-{}-{}",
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

    fn constraints_of(schema: &Schema) -> &Constraints {
        match schema {
            Schema::Constraints(rules) => rules,
            _ => panic!("expected compiled constraints"),
        }
    }

    fn feed_text(
        sampler: &mut StructuredSampler<'_>,
        tok: &crate::tekken::TekkenTokenizer,
        text: &str,
    ) -> String {
        let mut out = String::new();
        for id in tok.encode(text, false).unwrap() {
            match sampler.accept(id).unwrap() {
                StructuredEvent::Content(piece) | StructuredEvent::Reasoning(piece) => {
                    out.push_str(&piece)
                }
                StructuredEvent::Boundary | StructuredEvent::End => {
                    panic!("expected text event for {text:?}")
                }
            }
        }
        out
    }

    #[test]
    fn tekken_vocabulary_from_tekken_and_from_dir_keeps_raw_bytes() {
        let json = synthetic_tekken_json(36, 320);
        let tok = crate::tekken::TekkenTokenizer::from_json(&json).unwrap();
        let vocab = TokenVocabulary::from_tekken(&tok).unwrap();
        assert_eq!(vocab.pieces.len(), tok.vocab_size());
        for id in 0..tok.num_special_tokens() {
            assert_eq!(vocab.piece(id), None, "special {id}");
        }
        for byte in 0..=255u8 {
            let id = tok.num_special_tokens() + u32::from(byte);
            assert_eq!(vocab.piece(id), Some([byte].as_slice()), "byte {byte}");
        }
        let brace = tok.encode("{", false).unwrap();
        assert_eq!(brace.len(), 1);
        assert_eq!(vocab.piece(brace[0]), Some(b"{".as_slice()));

        let dir = tekken_dir("vocab", &json);
        let from_dir = TokenVocabulary::from_dir(&dir).unwrap();
        assert_eq!(from_dir.pieces, vocab.pieces);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn nemochonk_structured_enforces_json_object_schema_and_eos() {
        let json = synthetic_tekken_json(36, 320);
        let tok = crate::tekken::TekkenTokenizer::from_json(&json).unwrap();
        let vocab = TokenVocabulary::from_tekken(&tok).unwrap();
        let schema = Schema::compile(&json!({
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": false
        }))
        .unwrap();
        let params = SamplingParams {
            temperature: 1.0,
            min_p: 0.005,
            seed: Some(7),
            ..SamplingParams::default()
        };
        let eos = tok.encode_special("</s>").unwrap();
        let think = tok.encode_special("[THINK]").unwrap();
        let mut sampler =
            StructuredSampler::for_nemochonk(&vocab, constraints_of(&schema), params.clone(), false)
                .unwrap();
        assert!(!sampler.allows(eos));
        assert!(!sampler.allows(think));
        assert!(sampler.accept(eos).is_err());
        let invalid = tok.encode("no", false).unwrap();
        assert!(invalid.iter().any(|&id| !sampler.allows(id)));
        assert_eq!(feed_text(&mut sampler, &tok, r#"{"ok":true}"#), r#"{"ok":true}"#);
        assert!(sampler.complete());
        assert!(sampler.allows(eos));
        assert!(matches!(sampler.accept(eos).unwrap(), StructuredEvent::End));

        let mut thinking = StructuredSampler::for_nemochonk(
            &vocab,
            constraints_of(&schema),
            params.clone(),
            true,
        )
        .unwrap();
        assert!(thinking.allows(think));
        assert!(!thinking.allows(eos));
        assert!(matches!(
            thinking.accept(think).unwrap(),
            StructuredEvent::Boundary
        ));
        assert_eq!(feed_text(&mut thinking, &tok, "plan"), "plan");
        let close = tok.encode_special("[/THINK]").unwrap();
        assert!(matches!(
            thinking.accept(close).unwrap(),
            StructuredEvent::Boundary
        ));
        assert!(!thinking.allows(eos));
        assert_eq!(
            feed_text(&mut thinking, &tok, r#"{"ok":false}"#),
            r#"{"ok":false}"#
        );
        assert!(thinking.complete());
        assert!(matches!(thinking.accept(eos).unwrap(), StructuredEvent::End));

        let mut logits = vec![f32::NEG_INFINITY; vocab.pieces.len()];
        let open = tok.encode("{", false).unwrap()[0] as usize;
        let bracket = tok.encode("[", false).unwrap()[0] as usize;
        logits[open] = 4.0;
        logits[bracket] = 3.0;
        let any = Schema::Constraints(Box::default());
        let mut masked = StructuredSampler::for_nemochonk(
            &vocab,
            constraints_of(&any),
            params.clone(),
            false,
        )
        .unwrap();
        let probs = masked
            .probabilities(&logits, logits.len(), &params)
            .unwrap();
        assert!(probs[open] > 0.0);
        let strict = SamplingParams {
            min_p: 0.9,
            ..params
        };
        let filtered = masked
            .probabilities(&logits, logits.len(), &strict)
            .unwrap();
        assert_eq!(filtered[open], 1.0);
        assert_eq!(filtered[bracket], 0.0);
    }
}
