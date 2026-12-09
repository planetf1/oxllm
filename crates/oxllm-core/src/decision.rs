//! Decision routing: classify a request with a System One decision model
//! and route to the virtual model mapped to the winning outcome.
//!
//! The wire-shape analysis, tag stripping, fingerprinting and selection
//! here are pure functions over the parsed JSON payload, unit-tested
//! without I/O. The judge dispatch and session bookkeeping live in the
//! `oxllm` crate's routes, next to the rest of the request pipeline.
//! Design: `docs/decision-routing.md`.

use crate::config::ApiFormat;
use crate::state::{DecisionReason, DecisionRuntime, DecisionSnapshot};
use serde_json::{Map, Value};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

/// Question id used on the System One wire. The body builder and answer
/// parser take a single named question today; extra questions (workload,
/// sensitivity) can join under their own ids without a protocol change.
pub const DECISION_QUESTION_ID: &str = "tier";

/// What the wire shape says about the request, and the text to classify
/// when it says "new user turn".
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UserTurn {
    /// Last message is a genuine user turn; carries its stripped text.
    New(String),
    /// Mid-loop: tool results or tool messages follow the last genuine user
    /// text, or the last message is an assistant prefill.
    Continuation,
    /// No genuine user text at all (system-only, empty, image-only).
    None,
}

/// Hashes the decision memory key: decision name + session key (when
/// present) + conversation fingerprint. `DefaultHasher` (not a per-instance
/// `RandomState`) so entries kept across a reload stay reachable.
pub fn decision_key(decision: &str, session: Option<&str>, fingerprint: u64) -> u64 {
    let mut hasher = DefaultHasher::new();
    decision.hash(&mut hasher);
    session.hash(&mut hasher);
    fingerprint.hash(&mut hasher);
    hasher.finish()
}

/// 64-bit conversation fingerprint: opening text (first `system` or
/// `developer` message in an OpenAI body, or the top-level Anthropic
/// `system` field) plus the first user message text, both raw. Stable
/// across a linear conversation, changed by compaction.
pub fn conversation_fingerprint(payload: &Value, api: ApiFormat) -> u64 {
    let mut hasher = DefaultHasher::new();
    let messages = payload.get("messages").and_then(Value::as_array);
    let mut opening: Option<String> = None;
    let mut first_user: Option<String> = None;
    if api == ApiFormat::Anthropic {
        if let Some(system) = payload.get("system") {
            let text = content_text(system);
            if !text.is_empty() {
                opening = Some(text);
            }
        }
    }
    if let Some(messages) = messages {
        for message in messages {
            let role = message.get("role").and_then(Value::as_str).unwrap_or("");
            let text = message_content_text(message);
            match role {
                "system" | "developer" if opening.is_none() && !text.is_empty() => {
                    opening = Some(text);
                },
                "user" if first_user.is_none() && !text.is_empty() => {
                    first_user = Some(text);
                },
                _ => {},
            }
        }
    }
    opening.as_deref().hash(&mut hasher);
    first_user.as_deref().hash(&mut hasher);
    hasher.finish()
}

/// The last genuine user message: role `user`, non-empty text after
/// stripping, not made only of `tool_result` blocks. Returns its index and
/// text.
fn last_genuine_user(
    payload: &Value,
    api: ApiFormat,
    context_tags: &[String],
) -> Option<(usize, String)> {
    let messages = payload.get("messages").and_then(Value::as_array)?;
    let mut last_user: Option<(usize, String)> = None;
    for (idx, message) in messages.iter().enumerate() {
        if message.get("role").and_then(Value::as_str) != Some("user") {
            continue;
        }
        if api == ApiFormat::Anthropic {
            let has_tool_result = message
                .get("content")
                .and_then(Value::as_array)
                .map(|blocks| {
                    blocks
                        .iter()
                        .any(|b| b.get("type").and_then(Value::as_str) == Some("tool_result"))
                })
                .unwrap_or(false);
            if has_tool_result {
                continue;
            }
        }
        let text = strip_context_tags(&message_content_text(message), context_tags);
        if !text.is_empty() {
            last_user = Some((idx, text));
        }
    }
    last_user
}

/// Text of the last genuine user message regardless of what follows it:
/// used to classify a continuation that has no incumbent yet.
pub fn last_genuine_user_text(
    payload: &Value,
    api: ApiFormat,
    context_tags: &[String],
) -> Option<String> {
    last_genuine_user(payload, api, context_tags).map(|(_, text)| text)
}

/// Classifies the request from its wire shape and extracts the text of the
/// last genuine user message (context tags already stripped). A genuine
/// user message has role `user` with non-empty text after stripping and is
/// not made only of `tool_result` blocks. The request is a continuation
/// when any `tool_result` block or `role: tool` message appears after (or
/// within) that message, or when the last message is an assistant prefill:
/// harnesses append reminder text beside tool results, which must not turn
/// a tool step into a new turn.
pub fn classify_user_turn(payload: &Value, api: ApiFormat, context_tags: &[String]) -> UserTurn {
    let Some(messages) = payload.get("messages").and_then(Value::as_array) else {
        return UserTurn::None;
    };
    if messages.is_empty() {
        return UserTurn::None;
    }

    let Some((idx, text)) = last_genuine_user(payload, api, context_tags) else {
        return UserTurn::None;
    };

    // Tool activity after (or within, for OpenAI role:tool) the last genuine
    // user message means mid-loop.
    for message in messages.iter().skip(idx) {
        if message.get("role").and_then(Value::as_str) == Some("tool") {
            return UserTurn::Continuation;
        }
        if api == ApiFormat::Anthropic
            && message.get("role").and_then(Value::as_str) == Some("user")
            && message
                .get("content")
                .and_then(Value::as_array)
                .map(|blocks| {
                    blocks
                        .iter()
                        .any(|b| b.get("type").and_then(Value::as_str) == Some("tool_result"))
                })
                .unwrap_or(false)
        {
            return UserTurn::Continuation;
        }
    }
    // Assistant prefill: mid-generation, not a new turn.
    if messages
        .last()
        .and_then(|m| m.get("role"))
        .and_then(Value::as_str)
        == Some("assistant")
    {
        return UserTurn::Continuation;
    }
    if idx != messages.len() - 1 {
        return UserTurn::Continuation;
    }
    UserTurn::New(text)
}

/// Removes matched pairs of `<tag …>…</tag>` for each configured tag name.
/// Matched pairs only: an unterminated opener (`#include <memory>` in a
/// question about C++, a lone `<context>` in prose) is left as text.
/// Harness-injected blocks are always closed, so nothing real is lost.
pub fn strip_context_tags(text: &str, tags: &[String]) -> String {
    if tags.is_empty() || !text.contains('<') {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    'outer: while let Some(start) = rest.find('<') {
        let after = &rest[start + 1..];
        let Some(tag_end) = after.find('>').map(|i| i + start + 1) else {
            // Unterminated opener at the end: keep as text.
            out.push_str(rest);
            return out;
        };
        let name = &rest[start + 1..tag_end];
        let name = name.split_whitespace().next().unwrap_or("");
        let Some(tag) = tags.iter().find(|t| name == t.as_str()) else {
            // Some other tag: copy the opener, keep scanning.
            out.push_str(&rest[..tag_end]);
            rest = &rest[tag_end..];
            continue;
        };
        // Find the matching close after the opener; nesting of the same tag
        // is handled by depth counting.
        let opener = format!("<{}", tag);
        let closer = format!("</{}>", tag);
        let body_start = tag_end;
        let mut depth = 1usize;
        let mut cursor = body_start;
        let mut close_at: Option<usize> = None;
        while let Some(rel) = rest[cursor..].find('<') {
            let at = cursor + rel;
            if rest[at..].starts_with(&closer) {
                depth -= 1;
                if depth == 0 {
                    close_at = Some(at + closer.len());
                    break;
                }
                cursor = at + closer.len();
            } else if rest[at..].starts_with(&opener) {
                // Only count openers that introduce the bare tag (followed
                // by whitespace or `>`), not `<contextual`.
                let after_name = &rest[at + opener.len()..];
                if after_name.starts_with('>')
                    || after_name.starts_with(' ')
                    || after_name.starts_with('\n')
                {
                    depth += 1;
                }
                cursor = at + opener.len();
            } else {
                cursor = at + 1;
            }
        }
        match close_at {
            Some(end) => {
                rest = &rest[end..];
                continue 'outer;
            },
            None => {
                // Unterminated opener: keep everything as text.
                out.push_str(rest);
                return out;
            },
        }
    }
    out.push_str(rest);
    out
}

/// Text of one message: string `content`, or the concatenation of `text`
/// parts of a content-block array (OpenAI `text` type, Anthropic `text`
/// blocks). Images and tool results contribute nothing.
fn message_content_text(message: &Value) -> String {
    match message.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(blocks)) => blocks
            .iter()
            .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

/// Text of an Anthropic top-level `system` field (string or block array).
fn content_text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Array(blocks) => blocks
            .iter()
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

/// Caps the judged text at `max_chars` Unicode scalar values, keeping the
/// head and the tail with an elision marker between (instructions often
/// sit after a long paste).
pub fn cap_text(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_string();
    }
    let head = max_chars * 2 / 3;
    let tail = max_chars - head;
    let head_end = text
        .char_indices()
        .nth(head)
        .map(|(i, _)| i)
        .unwrap_or(text.len());
    let tail_start = text
        .char_indices()
        .nth(count - tail)
        .map(|(i, _)| i)
        .unwrap_or(text.len());
    format!(
        "{}\n[…{} chars elided…]\n{}",
        &text[..head_end],
        count - max_chars,
        &text[tail_start..]
    )
}

/// The selection step: argmax with tie-break, per-outcome bars, and
/// hysteresis against the incumbent. Pure; unit-tested without I/O.
pub struct Choice {
    pub outcome: String,
    pub raw_outcome: String,
    pub reason: DecisionReason,
    /// Probability of `outcome` in the judge's vector, when one ran.
    pub probability: Option<f64>,
}

pub fn choose(
    runtime: &DecisionRuntime,
    probabilities: &Map<String, Value>,
    incumbent: Option<&DecisionSnapshot>,
) -> Choice {
    let fallback = runtime.fallback_outcome.clone();
    // Raw argmax over the configured outcomes, ties resolved by the
    // configured order among the tied outcomes only.
    let mut ranked: Vec<(&String, f64)> = runtime
        .outcomes
        .keys()
        .map(|outcome| {
            let p = probabilities
                .get(outcome)
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            (outcome, p)
        })
        .collect();
    ranked.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| tie_rank(runtime, a.0).cmp(&tie_rank(runtime, b.0)))
    });
    let (raw_outcome, raw_p) = ranked
        .first()
        .map(|(o, p)| ((*o).clone(), *p))
        .unwrap_or((fallback.clone(), 0.0));

    // Per-outcome bar: a winner below its bar degrades to the fallback. A
    // bar on the fallback itself is a no-op.
    let mut outcome = raw_outcome.clone();
    let mut reason = DecisionReason::Judged;
    if outcome != fallback {
        if let Some(bar) = runtime.min_probability.get(&raw_outcome) {
            if raw_p < *bar {
                outcome = fallback.clone();
                reason = DecisionReason::LowConfidence;
            }
        }
    }

    // Hysteresis: a challenger must beat the incumbent's current
    // probability by the margin, or the session holds (a switch moves to a
    // different chain and discards the upstream prompt cache). A degraded
    // incumbent counts as no incumbent.
    if reason == DecisionReason::Judged && runtime.hysteresis_margin > 0.0 && outcome != fallback {
        if let Some(incumbent) = incumbent {
            if !incumbent.degraded
                && incumbent.outcome != outcome
                && runtime.outcomes.contains_key(&incumbent.outcome)
            {
                let incumbent_p = incumbent
                    .probabilities
                    .as_ref()
                    .and_then(|m| m.get(&incumbent.outcome))
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                let challenger_p = probabilities
                    .get(&outcome)
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                if challenger_p - incumbent_p < runtime.hysteresis_margin {
                    outcome = incumbent.outcome.clone();
                    reason = DecisionReason::Held;
                }
            }
        }
    }

    let probability = probabilities
        .get(&outcome)
        .and_then(Value::as_f64)
        .or_else(|| (outcome == raw_outcome).then_some(raw_p));
    Choice {
        outcome,
        raw_outcome,
        reason,
        probability,
    }
}

/// Tie-break rank, lower wins: configured order first, then the fallback
/// outcome, then criteria order (the map's preserved document order).
fn tie_rank(runtime: &DecisionRuntime, outcome: &str) -> (usize, usize) {
    if let Some(pos) = runtime.tie_break.iter().position(|t| t == outcome) {
        return (0, pos);
    }
    if outcome == runtime.fallback_outcome {
        return (1, 0);
    }
    let criteria_pos = runtime
        .question
        .get("criteria")
        .and_then(Value::as_object)
        .and_then(|m| m.keys().position(|k| k == outcome))
        .unwrap_or(usize::MAX);
    (2, criteria_pos)
}

/// Builds the System One request body for the judge. The question object is
/// cloned from the pre-built ordered value, so criteria order survives;
/// serde_json's `preserve_order` keeps it through serialisation.
pub fn judge_body(runtime: &DecisionRuntime, prompt: &str) -> Value {
    let mut questions = Map::new();
    questions.insert(DECISION_QUESTION_ID.to_string(), runtime.question.clone());
    let mut body = Map::new();
    body.insert("model".to_string(), Value::String(runtime.judge.clone()));
    body.insert("state".to_string(), serde_json::json!({ "prompt": prompt }));
    body.insert("questions".to_string(), Value::Object(questions));
    Value::Object(body)
}

/// The judge's answer: the chosen outcome and its probability vector.
#[derive(Debug, Clone, PartialEq)]
pub struct JudgeAnswer {
    pub choice: String,
    pub probabilities: Map<String, Value>,
}

/// Parses a System One response body. Anything unexpected is `None`
/// (reason `bad_answer`): missing answer, non-choice type, unknown choice,
/// missing or non-numeric probabilities.
pub fn parse_judge_answer(body: &Value) -> Option<JudgeAnswer> {
    let answer = body.get("answers")?.get(DECISION_QUESTION_ID)?;
    if answer.get("type").and_then(Value::as_str) != Some("choice") {
        return None;
    }
    let choice = answer.get("choice")?.as_str()?.to_string();
    let probabilities = answer.get("probabilities")?.as_object()?.clone();
    if probabilities.is_empty() {
        return None;
    }
    if probabilities.values().any(|v| v.as_f64().is_none()) {
        return None;
    }
    Some(JudgeAnswer {
        choice,
        probabilities,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{DecisionConfig, DecisionQuestion};
    use std::collections::HashMap;

    fn runtime() -> DecisionRuntime {
        let mut criteria = Map::new();
        for (k, v) in [
            ("easy", "Factual Q&A"),
            ("standard", "Ordinary work"),
            ("complex", "Design decisions"),
        ] {
            criteria.insert(k.to_string(), Value::String(v.to_string()));
        }
        let cfg = DecisionConfig {
            judge: "judge".to_string(),
            fallback: "standard".to_string(),
            outcomes: HashMap::from([
                ("easy".to_string(), "easy-vm".to_string()),
                ("standard".to_string(), "standard-vm".to_string()),
                ("complex".to_string(), "complex-vm".to_string()),
            ]),
            question: DecisionQuestion {
                instructions: "Classify.".to_string(),
                criteria,
            },
            timeout_ms: 1500,
            max_chars: 8000,
            context_tags: default_tags(),
            tie_break: Vec::new(),
            hysteresis_margin: 0.2,
            min_probability: HashMap::new(),
        };
        DecisionRuntime::from_config("auto", &cfg)
    }

    fn default_tags() -> Vec<String> {
        ["context", "system-reminder", "memory"]
            .iter()
            .map(|s| s.to_string())
            .collect()
    }

    fn probs(p: &[(&str, f64)]) -> Map<String, Value> {
        p.iter()
            .map(|(k, v)| (k.to_string(), serde_json::json!(v)))
            .collect()
    }

    #[test]
    fn test_choose_argmax_and_tie() {
        let rt = runtime();
        let c = choose(
            &rt,
            &probs(&[("easy", 0.7), ("standard", 0.2), ("complex", 0.1)]),
            None,
        );
        assert_eq!(c.outcome, "easy");
        assert_eq!(c.reason, DecisionReason::Judged);
        // Exact tie: default tie-break prefers the fallback.
        let c = choose(
            &rt,
            &probs(&[("easy", 0.5), ("standard", 0.5), ("complex", 0.0)]),
            None,
        );
        assert_eq!(c.outcome, "standard");
    }

    #[test]
    fn test_choose_min_probability_bar() {
        let mut rt = runtime();
        rt.min_probability.insert("complex".to_string(), 0.5);
        let c = choose(
            &rt,
            &probs(&[("easy", 0.1), ("standard", 0.2), ("complex", 0.4)]),
            None,
        );
        assert_eq!(c.raw_outcome, "complex");
        assert_eq!(c.outcome, "standard");
        assert_eq!(c.reason, DecisionReason::LowConfidence);
        // A bar on the fallback itself is a no-op.
        rt.min_probability.insert("standard".to_string(), 0.9);
        let c = choose(
            &rt,
            &probs(&[("easy", 0.05), ("standard", 0.1), ("complex", 0.0)]),
            None,
        );
        assert_eq!(c.outcome, "standard");
        assert_eq!(c.reason, DecisionReason::Judged);
    }

    #[test]
    fn test_choose_hysteresis_hold_and_switch() {
        let rt = runtime();
        let incumbent = DecisionSnapshot {
            outcome: "standard".to_string(),
            probabilities: Some(probs(&[("easy", 0.3), ("standard", 0.6), ("complex", 0.1)])),
            degraded: false,
        };
        // Challenger wins by less than the margin: hold.
        let c = choose(
            &rt,
            &probs(&[("easy", 0.72), ("standard", 0.6), ("complex", 0.0)]),
            Some(&incumbent),
        );
        assert_eq!(c.raw_outcome, "easy");
        assert_eq!(c.outcome, "standard");
        assert_eq!(c.reason, DecisionReason::Held);
        // Challenger wins by more than the margin: switch.
        let c = choose(
            &rt,
            &probs(&[("easy", 0.85), ("standard", 0.1), ("complex", 0.0)]),
            Some(&incumbent),
        );
        assert_eq!(c.outcome, "easy");
        assert_eq!(c.reason, DecisionReason::Judged);
        // A degraded incumbent is no incumbent.
        let degraded = DecisionSnapshot {
            outcome: "standard".to_string(),
            probabilities: None,
            degraded: true,
        };
        let c = choose(
            &rt,
            &probs(&[("easy", 0.72), ("standard", 0.6), ("complex", 0.0)]),
            Some(&degraded),
        );
        assert_eq!(c.outcome, "easy");
    }

    #[test]
    fn test_strip_matched_pairs_only() {
        let tags = default_tags();
        assert_eq!(
            strip_context_tags(
                "<context source=\"ram\">memory block</context>what is 2+2",
                &tags
            ),
            "what is 2+2"
        );
        // Nested same-tag blocks.
        assert_eq!(
            strip_context_tags("<context>a<context>b</context>c</context>real", &tags),
            "real"
        );
        // Unterminated opener stays as text (#include <memory>).
        assert_eq!(
            strip_context_tags("how do I use #include <memory> in C++", &tags),
            "how do I use #include <memory> in C++"
        );
        // A lone <context> opener with no close stays.
        assert_eq!(
            strip_context_tags("we discussed <context once", &tags),
            "we discussed <context once"
        );
        // Other tags untouched.
        assert_eq!(
            strip_context_tags("<b>bold</b> question", &tags),
            "<b>bold</b> question"
        );
        // Unterminated known tag keeps everything.
        assert_eq!(
            strip_context_tags("start <context>never closed", &tags),
            "start <context>never closed"
        );
        // A message that is only context tags has no genuine text.
        assert_eq!(strip_context_tags("<memory>x</memory>", &tags), "");
    }

    #[test]
    fn test_classify_openai_shapes() {
        let tags = default_tags();
        let new = serde_json::json!({
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hello"}
            ]
        });
        assert_eq!(
            classify_user_turn(&new, ApiFormat::Openai, &tags),
            UserTurn::New("hello".to_string())
        );
        // Tool result after the user message: continuation.
        let cont = serde_json::json!({
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": null, "tool_calls": []},
                {"role": "tool", "content": "result"}
            ]
        });
        assert_eq!(
            classify_user_turn(&cont, ApiFormat::Openai, &tags),
            UserTurn::Continuation
        );
        // Assistant prefill last: continuation.
        let prefill = serde_json::json!({
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "partial"}
            ]
        });
        assert_eq!(
            classify_user_turn(&prefill, ApiFormat::Openai, &tags),
            UserTurn::Continuation
        );
        // System-only: no input.
        let sys_only = serde_json::json!({
            "messages": [{"role": "system", "content": "sys"}]
        });
        assert_eq!(
            classify_user_turn(&sys_only, ApiFormat::Openai, &tags),
            UserTurn::None
        );
        // Context-tag-only user message is not genuine.
        let tagged = serde_json::json!({
            "messages": [
                {"role": "user", "content": "<system-reminder>injected</system-reminder>"}
            ]
        });
        assert_eq!(
            classify_user_turn(&tagged, ApiFormat::Openai, &tags),
            UserTurn::None
        );
        // Mixed multi-part content: text part survives stripping.
        let mixed = serde_json::json!({
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "<context>memory</context>"},
                    {"type": "text", "text": "real question"}
                ]}
            ]
        });
        assert_eq!(
            classify_user_turn(&mixed, ApiFormat::Openai, &tags),
            UserTurn::New("real question".to_string())
        );
    }

    #[test]
    fn test_classify_anthropic_shapes() {
        let tags = default_tags();
        // tool_result beside a reminder text block: continuation.
        let cont = serde_json::json!({
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": []},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t", "content": "r"},
                    {"type": "text", "text": "<system-reminder>reminder</system-reminder>"}
                ]}
            ]
        });
        assert_eq!(
            classify_user_turn(&cont, ApiFormat::Anthropic, &tags),
            UserTurn::Continuation
        );
        // New turn with block content.
        let new = serde_json::json!({
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "real question"}
                ]}
            ]
        });
        assert_eq!(
            classify_user_turn(&new, ApiFormat::Anthropic, &tags),
            UserTurn::New("real question".to_string())
        );
        // Image-only turn: no input.
        let image = serde_json::json!({
            "messages": [
                {"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "data": "..."}}
                ]}
            ]
        });
        assert_eq!(
            classify_user_turn(&image, ApiFormat::Anthropic, &tags),
            UserTurn::None
        );
    }

    #[test]
    fn test_fingerprint_distinguishes_openings() {
        let a = serde_json::json!({
            "system": "You are a coder.",
            "messages": [{"role": "user", "content": "hello"}]
        });
        let b = serde_json::json!({
            "system": "You are a writer.",
            "messages": [{"role": "user", "content": "hello"}]
        });
        assert_ne!(
            conversation_fingerprint(&a, ApiFormat::Anthropic),
            conversation_fingerprint(&b, ApiFormat::Anthropic)
        );
        // Same conversation, more messages: stable.
        let a2 = serde_json::json!({
            "system": "You are a coder.",
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi"},
                {"role": "user", "content": "more"}
            ]
        });
        assert_eq!(
            conversation_fingerprint(&a, ApiFormat::Anthropic),
            conversation_fingerprint(&a2, ApiFormat::Anthropic)
        );
        // OpenAI developer role participates.
        let c = serde_json::json!({
            "messages": [
                {"role": "developer", "content": "dev instructions"},
                {"role": "user", "content": "hello"}
            ]
        });
        let d = serde_json::json!({
            "messages": [
                {"role": "developer", "content": "other instructions"},
                {"role": "user", "content": "hello"}
            ]
        });
        assert_ne!(
            conversation_fingerprint(&c, ApiFormat::Openai),
            conversation_fingerprint(&d, ApiFormat::Openai)
        );
    }

    #[test]
    fn test_cap_text_on_char_boundary() {
        let text = "é".repeat(100);
        let capped = cap_text(&text, 10);
        assert!(capped.chars().count() <= 10 + 40); // marker text is ASCII
                                                    // Multi-byte boundary does not panic.
        let _ = cap_text("日本語のテキスト", 4);
    }

    #[test]
    fn test_parse_judge_answer() {
        let good = serde_json::json!({
            "answers": {"tier": {"type": "choice", "choice": "easy",
                "probabilities": {"easy": 0.9, "standard": 0.1}}}
        });
        let a = parse_judge_answer(&good).unwrap();
        assert_eq!(a.choice, "easy");
        // Missing probabilities.
        let bad = serde_json::json!({
            "answers": {"tier": {"type": "choice", "choice": "easy"}}
        });
        assert!(parse_judge_answer(&bad).is_none());
        // Wrong type.
        let bad = serde_json::json!({
            "answers": {"tier": {"type": "score", "score": 0.5}}
        });
        assert!(parse_judge_answer(&bad).is_none());
    }

    #[test]
    fn test_judge_body_preserves_criteria_order() {
        let rt = runtime();
        let body = judge_body(&rt, "prompt text");
        let serialized = serde_json::to_string(&body).unwrap();
        let criteria_start = serialized.find("\"criteria\"").unwrap();
        let rest = &serialized[criteria_start..];
        let easy = rest.find("\"easy\"").unwrap();
        let standard = rest.find("\"standard\"").unwrap();
        let complex = rest.find("\"complex\"").unwrap();
        assert!(easy < standard && standard < complex, "{serialized}");
    }
}
