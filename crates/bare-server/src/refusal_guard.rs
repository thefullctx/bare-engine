//! Detects repeated permission refusals in the current user turn.

use serde_json::{json, Value};
use std::collections::HashMap;

pub(crate) enum Action {
    Continue,
    Nudge(String),
    Stop(String),
}

fn plain_text(value: &Value) -> String {
    if let Some(s) = value.as_str() {
        return s.to_owned();
    }
    value
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|part| {
            if part["type"] == "text" || part["type"] == "input_text" {
                part["text"].as_str()
            } else {
                part.as_str()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn permission_refusal(s: &str) -> bool {
    [
        "permission denied",
        "permission was denied",
        "permission was not granted",
        "permission required",
        "requires approval",
        "approval required",
        "approval needed",
        "approval was denied",
        "approval denied",
        "access denied",
        "not approved",
        "user denied",
        "user rejected",
        "user declined",
        "user refused",
        "rejected by the user",
        "denied by the user",
        "operation not permitted",
        "blocked by policy",
        "not allowed to proceed",
        "not allowed by",
        "authorization required",
        "not authorized",
    ]
    .iter()
    .any(|phrase| s.contains(phrase))
}

pub(crate) fn evaluate(messages: &[Value]) -> Action {
    let mut calls = HashMap::new();
    for message in messages.iter().filter(|m| m["role"] == "assistant") {
        for call in message["tool_calls"].as_array().into_iter().flatten() {
            if let (Some(id), Some(name)) = (call["id"].as_str(), call["function"]["name"].as_str())
            {
                calls.insert(id, name);
            }
        }
    }
    let start = messages
        .iter()
        .rposition(|m| m["role"] == "user" && !plain_text(&m["content"]).trim().is_empty())
        .map_or(0, |i| i + 1);

    let mut streaks: HashMap<&str, (String, usize, usize)> = HashMap::new();
    for (index, msg) in messages[start..].iter().enumerate() {
        if msg["role"] != "tool" {
            continue;
        }
        let Some(name) = msg["name"]
            .as_str()
            .filter(|name| !name.is_empty())
            .or_else(|| {
                msg["tool_call_id"]
                    .as_str()
                    .and_then(|id| calls.get(id).copied())
            })
        else {
            continue;
        };
        let normalized = plain_text(&msg["content"])
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_lowercase();
        if msg["is_error"] != true && !permission_refusal(&normalized) {
            streaks.remove(name);
            continue;
        }
        let entry = streaks.entry(name).or_default();
        if entry.0 != normalized {
            *entry = (normalized, 0, index);
        }
        entry.1 += 1;
        entry.2 = index;
    }
    let Some((name, (_, count, _))) = streaks.into_iter().max_by_key(|(_, (_, n, i))| (*n, *i))
    else {
        return Action::Continue;
    };
    let name: String = name
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
        .take(64)
        .collect();
    let tool = if name.is_empty() {
        "the tool".to_owned()
    } else {
        format!("the {name} tool")
    };
    match count {
        0..=2 => Action::Continue,
        3..=7 => Action::Nudge(format!("The call to {tool} was refused {count} times with the same result. Do not call it again in this turn. Finish without it and tell the user what approval is required.")),
        _ => Action::Stop(format!("The call to {tool} was refused {count} times. How would you like me to proceed with the required approval or a different approach?")),
    }
}

/// Adds `reminder` to the last user or tool message, for templates that take system messages
/// only at the start. Text there would change the prompt from its first tokens on, and with it
/// every cached prefix. The refusals that lead to a reminder are at the end anyway.
pub(crate) fn insert_reminder(messages: &mut Vec<Value>, reminder: &str) {
    let last = messages
        .iter_mut()
        .rfind(|m| matches!(m["role"].as_str(), Some("user" | "tool")));
    match last.map(|m| &mut m["content"]) {
        Some(Value::String(text)) => {
            text.push_str("\n\n");
            text.push_str(reminder);
        }
        Some(Value::Array(parts)) => {
            parts.push(json!({"type":"text","text":format!("\n\n{reminder}")}));
        }
        _ => messages.push(json!({"role":"user","content":reminder})),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn history(n: usize) -> Vec<Value> {
        let mut messages = vec![json!({"role":"user","content":"Run the check"})];
        for i in 0..n {
            messages.push(
                json!({"role":"assistant","tool_calls":[{"id":format!("call_{i}"),
                "function":{"name":"Shell"}}]}),
            );
            messages.push(json!({"role":"tool","tool_call_id":format!("call_{i}"),
                "content":if i % 2 == 0 {"Permission denied"} else {"  permission   denied\n"}}));
        }
        messages
    }

    #[test]
    fn refusal_thresholds_and_turn_reset() {
        assert!(matches!(evaluate(&history(2)), Action::Continue));
        for n in [3, 7] {
            assert!(
                matches!(evaluate(&history(n)), Action::Nudge(s) if s.contains(&n.to_string()) && s.contains("Shell"))
            );
        }
        assert!(
            matches!(evaluate(&history(8)), Action::Stop(s) if s.contains("8") && s.contains("Shell"))
        );
        let mut messages = history(8);
        messages.push(
            json!({"role":"user","content":[{"type":"text","text":"Please try another way"}]}),
        );
        assert!(matches!(evaluate(&messages), Action::Continue));
    }

    #[test]
    fn reminder_changes_only_the_last_user_or_tool_message() {
        for content in [json!("denied"), json!([{"type":"text","text":"denied"}])] {
            let mut messages = history(3);
            messages.last_mut().unwrap()["content"] = content;
            messages.push(json!({"role":"assistant","content":"Hm."}));
            let before = messages.clone();
            insert_reminder(&mut messages, "Stop.");
            assert_eq!(messages.len(), before.len());
            let changed: Vec<_> = (0..before.len())
                .filter(|&i| messages[i] != before[i])
                .collect();
            assert_eq!(changed, [6]);
            let text = plain_text(&messages[6]["content"]);
            assert!(
                text.starts_with("denied") && text.ends_with("\n\nStop."),
                "{text}"
            );
        }
        let mut messages = vec![json!({"role":"system","content":"Be brief."})];
        insert_reminder(&mut messages, "Stop.");
        assert_eq!(messages[1], json!({"role":"user","content":"Stop."}));
    }

    #[test]
    fn explicit_error_and_successful_result() {
        let mut messages = history(3);
        for m in messages.iter_mut().filter(|m| m["role"] == "tool") {
            m["content"] = json!([{"type":"text","text":"not executed"}]);
            m["is_error"] = json!(true);
        }
        assert!(matches!(evaluate(&messages), Action::Nudge(_)));
        messages.push(json!({"role":"tool","name":"Shell","content":"Succeeded"}));
        assert!(matches!(evaluate(&messages), Action::Continue));
    }
}
