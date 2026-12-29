//! Model metadata: the context window, output cap and capabilities each
//! served model carries, surfaced through `GET /v1/models` so OpenAI-compatible
//! clients (notably Hermes Agent) can size their sessions to what the routed
//! backend actually accepts instead of falling back to their own default.
//!
//! Two sources, merged at read time:
//!   * explicit administrator configuration (`[providers.<n>.model_metadata]`),
//!     which always wins where a field is set;
//!   * a cached probe of each OpenAI-format provider's own `/models` endpoint,
//!     refreshed on a timer and never blocking request handling: when the
//!     provider is unreachable the last known values keep serving.

use crate::config::ApiFormat;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::time::Duration;

/// Context-window keys on an upstream `/models` object, read top-level only
/// (mirrors Hermes' probe list, so a proxy and its clients agree). `max_tokens`
/// is deliberately absent: on OpenAI-compatible endpoints it is the OUTPUT cap,
/// not the window.
const UPSTREAM_CONTEXT_KEYS: &[&str] = &[
    "context_size",
    "context_length",
    "context_window",
    "max_context_length",
    "max_position_embeddings",
    "max_model_len",
    "max_input_tokens",
    "max_sequence_length",
    "max_seq_len",
    "n_ctx",
];

/// Output-cap keys on an upstream `/models` object.
const UPSTREAM_MAX_OUTPUT_KEYS: &[&str] = &["max_output_tokens", "max_completion_tokens"];

/// Feature tags (Novita-style `features`, similar lists elsewhere) that mean
/// tool/function calling and reasoning.
const UPSTREAM_TOOLS_FEATURES: &[&str] =
    &["function-calling", "function_calling", "tools", "tool-use"];
const UPSTREAM_REASONING_FEATURES: &[&str] = &["reasoning", "thinking"];

/// A window above this is upstream garbage (token counts, not context), so it
/// is ignored rather than advertised. 10M tokens comfortably covers every
/// announced frontier window.
const SANE_VALUE_MAX: u64 = 10_000_000;

/// Cached upstream metadata: (provider name, upstream model id) -> metadata.
pub type UpstreamMetaStore = HashMap<(String, String), ModelMeta>;

/// One model's metadata. Every field is `None` when unknown — values are only
/// ever advertised, never invented.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModelMeta {
    /// Maximum tokens (input + output) the model accepts in one request.
    pub context_length: Option<u64>,
    /// Maximum output tokens per request, when the upstream declares one.
    pub max_output_tokens: Option<u64>,
    /// Supports tools / function calling.
    pub tools: Option<bool>,
    /// Accepts image (vision) input.
    pub vision: Option<bool>,
    /// Produces reasoning (thinking) output.
    pub reasoning: Option<bool>,
}

impl ModelMeta {
    /// Merges an upstream reading under this (config-declared) one: an
    /// explicitly configured field always wins; upstream values fill the gaps.
    pub fn merge_under_config(mut self, upstream: &ModelMeta) -> ModelMeta {
        if self.context_length.is_none() {
            self.context_length = upstream.context_length;
        }
        if self.max_output_tokens.is_none() {
            self.max_output_tokens = upstream.max_output_tokens;
        }
        if self.tools.is_none() {
            self.tools = upstream.tools;
        }
        if self.vision.is_none() {
            self.vision = upstream.vision;
        }
        if self.reasoning.is_none() {
            self.reasoning = upstream.reasoning;
        }
        self
    }

    /// True when no field is known.
    pub fn is_empty(&self) -> bool {
        self.context_length.is_none()
            && self.max_output_tokens.is_none()
            && self.tools.is_none()
            && self.vision.is_none()
            && self.reasoning.is_none()
    }

    /// The metadata a whole virtual model guarantees to clients: a field is
    /// advertised only when EVERY leaf candidate carries it (any candidate in
    /// the chain may take the request, so an unknown or smaller window voids
    /// a larger guarantee), numeric fields as the minimum and booleans as
    /// AND. Empty (all-`None`) when nothing is known or the list is empty.
    pub fn aggregate(candidates: impl IntoIterator<Item = ModelMeta>) -> ModelMeta {
        let metas: Vec<ModelMeta> = candidates.into_iter().collect();
        if metas.is_empty() {
            return ModelMeta::default();
        }
        // A field survives only when every candidate declares it.
        let all_declared = |get: fn(&ModelMeta) -> Option<u64>| -> Option<u64> {
            let vals: Vec<u64> = metas.iter().filter_map(get).collect();
            if vals.len() == metas.len() {
                vals.iter().copied().min()
            } else {
                None
            }
        };
        let all_true = |get: fn(&ModelMeta) -> Option<bool>| -> Option<bool> {
            let vals: Vec<bool> = metas.iter().filter_map(get).collect();
            if vals.len() == metas.len() {
                Some(vals.iter().all(|v| *v))
            } else {
                None
            }
        };
        ModelMeta {
            context_length: all_declared(|m| m.context_length),
            max_output_tokens: all_declared(|m| m.max_output_tokens),
            tools: all_true(|m| m.tools),
            vision: all_true(|m| m.vision),
            reasoning: all_true(|m| m.reasoning),
        }
    }
}

fn sane_positive(value: Option<&Value>) -> Option<u64> {
    let n = value?.as_u64()?;
    if n > 0 && n <= SANE_VALUE_MAX {
        Some(n)
    } else {
        None
    }
}

fn feature_flags(features: Option<&Value>) -> (Option<bool>, Option<bool>) {
    let Some(list) = features.and_then(|f| f.as_array()) else {
        return (None, None);
    };
    let tags: Vec<&str> = list.iter().filter_map(|v| v.as_str()).collect();
    (
        UPSTREAM_TOOLS_FEATURES
            .iter()
            .any(|f| tags.contains(f))
            .then_some(true),
        UPSTREAM_REASONING_FEATURES
            .iter()
            .any(|f| tags.contains(f))
            .then_some(true),
    )
}

/// Parses one upstream `/models` entry into metadata. Only what the entry
/// actually declares is read; nothing is defaulted.
pub fn parse_upstream_model_entry(entry: &Value) -> ModelMeta {
    if !entry.is_object() {
        return ModelMeta::default();
    }
    let context_length = UPSTREAM_CONTEXT_KEYS
        .iter()
        .find_map(|k| sane_positive(entry.get(k)))
        .or_else(|| sane_positive(entry.get("max_tokens")));
    let max_output_tokens = UPSTREAM_MAX_OUTPUT_KEYS
        .iter()
        .find_map(|k| sane_positive(entry.get(k)))
        // On OpenAI-compatible passthroughs `max_tokens` is the output cap;
        // use it when no explicit output key is declared.
        .or_else(|| sane_positive(entry.get("max_tokens")));
    let (tools, reasoning) = feature_flags(entry.get("features"));
    let vision = entry
        .get("input_modalities")
        .and_then(|m| m.as_array())
        .map(|m| m.iter().filter_map(|v| v.as_str()).any(|s| s == "image"))
        .map(Some)
        .unwrap_or(None);
    ModelMeta {
        context_length,
        max_output_tokens,
        tools,
        vision,
        reasoning,
    }
}

/// Parses an upstream `/models` payload (OpenAI shape: `{"data": [...]}`),
/// keeping only the provider's configured model ids.
pub fn parse_upstream_models(
    payload: &Value,
    wanted: &HashSet<String>,
) -> HashMap<String, ModelMeta> {
    let mut result = HashMap::new();
    let Some(data) = payload.get("data").and_then(|d| d.as_array()) else {
        return result;
    };
    for entry in data {
        let Some(id) = entry.get("id").and_then(|i| i.as_str()) else {
            continue;
        };
        if !wanted.contains(id) {
            continue;
        }
        let meta = parse_upstream_model_entry(entry);
        if !meta.is_empty() {
            result.insert(id.to_string(), meta);
        }
    }
    result
}

/// Fetches one provider's `/models` metadata. Returns `None` on any failure
/// (unreachable upstream, non-200, unparseable body): the caller keeps the
/// previously cached values, so an outage never blanks what clients were told.
#[allow(clippy::too_many_arguments)]
pub async fn fetch_provider_models(
    client: &reqwest::Client,
    provider_name: &str,
    base_url: &reqwest::Url,
    api_format: ApiFormat,
    api_key: &str,
    auth_header: Option<&reqwest::header::HeaderName>,
    models: &[String],
) -> Option<HashMap<String, ModelMeta>> {
    if api_format != ApiFormat::Openai {
        // Anthropic-format /models objects carry no window or capability
        // fields; nothing to read, and the config table covers them.
        return None;
    }
    let url = base_url.join("models").ok()?;
    let mut req = client.get(url.as_str()).timeout(Duration::from_secs(20));
    match auth_header {
        Some(name) => req = req.header(name, api_key),
        None => req = req.header("Authorization", format!("Bearer {api_key}")),
    }
    let response = req.send().await.ok()?;
    if !response.status().is_success() {
        tracing::debug!(
            provider = provider_name,
            status = %response.status(),
            "model metadata probe rejected"
        );
        return None;
    }
    let payload: Value = response.json().await.ok()?;
    let wanted: HashSet<String> = models.iter().cloned().collect();
    Some(parse_upstream_models(&payload, &wanted))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parse_novita_style_entry() {
        let entry = json!({
            "id": "zai-org/glm-5.3-flash",
            "context_size": 1048576,
            "max_output_tokens": 131072,
            "features": ["function-calling", "structured-outputs", "reasoning"],
            "input_modalities": ["text", "image", "video"]
        });
        let meta = parse_upstream_model_entry(&entry);
        assert_eq!(meta.context_length, Some(1048576));
        assert_eq!(meta.max_output_tokens, Some(131072));
        assert_eq!(meta.tools, Some(true));
        assert_eq!(meta.vision, Some(true));
        assert_eq!(meta.reasoning, Some(true));
    }

    /// `max_tokens` alone is an OUTPUT cap on OpenAI-compatible passthroughs
    /// and must not be read as the window when a real window key exists.
    #[test]
    fn parse_prefers_window_keys_over_max_tokens() {
        let entry = json!({"id": "m", "context_size": 262144, "max_tokens": 8192});
        let meta = parse_upstream_model_entry(&entry);
        assert_eq!(meta.context_length, Some(262144));
        assert_eq!(meta.max_output_tokens, Some(8192));
    }

    #[test]
    fn parse_empty_entry_yields_nothing() {
        let meta = parse_upstream_model_entry(&json!({"id": "m", "object": "model"}));
        assert!(meta.is_empty());
        // Garbage window sizes are ignored, not advertised.
        let meta =
            parse_upstream_model_entry(&json!({"id": "m", "context_size": 999_999_999_999u64}));
        assert!(meta.is_empty());
    }

    #[test]
    fn parse_filters_unconfigured_models() {
        let payload = json!({"data": [
            {"id": "a", "context_size": 1000},
            {"id": "b", "context_size": 2000}
        ]});
        let mut wanted = HashSet::new();
        wanted.insert("a".to_string());
        let parsed = parse_upstream_models(&payload, &wanted);
        assert_eq!(parsed.len(), 1);
        assert!(parsed.contains_key("a"));
    }

    #[test]
    fn aggregate_takes_min_and_ands_booleans() {
        let agg = ModelMeta::aggregate([
            ModelMeta {
                context_length: Some(1_048_576),
                tools: Some(true),
                ..Default::default()
            },
            ModelMeta {
                context_length: Some(262_144),
                tools: Some(true),
                vision: Some(true),
                ..Default::default()
            },
        ]);
        assert_eq!(agg.context_length, Some(262_144));
        assert_eq!(agg.tools, Some(true));
        // Only one candidate is known-vision, and the other is silent, so the
        // route cannot guarantee vision.
        assert_eq!(agg.vision, None);
        assert!(agg.reasoning.is_none() || agg.reasoning == Some(true));
    }

    /// A candidate with no known window voids the route's guarantee: the
    /// smallest declared window is no longer an upper bound.
    #[test]
    fn aggregate_unknown_candidate_voids_guarantee() {
        let agg = ModelMeta::aggregate([
            ModelMeta {
                context_length: Some(1_048_576),
                ..Default::default()
            },
            ModelMeta::default(),
        ]);
        assert_eq!(agg.context_length, None);
        assert!(agg.is_empty());
    }

    #[test]
    fn aggregate_empty_is_empty() {
        assert!(ModelMeta::aggregate(Vec::new()).is_empty());
    }

    #[test]
    fn config_wins_over_upstream() {
        let config = ModelMeta {
            context_length: Some(1_000_000),
            tools: Some(true),
            ..Default::default()
        };
        let upstream = ModelMeta {
            context_length: Some(131_072),
            vision: Some(true),
            ..Default::default()
        };
        let merged = config.clone().merge_under_config(&upstream);
        assert_eq!(merged.context_length, Some(1_000_000));
        assert_eq!(merged.vision, Some(true));
        assert_eq!(merged.tools, Some(true));
    }

    /// Live probe against a mock HTTP server speaking the Novita payload
    /// shape, plus the unreachable-upstream case: the caller must see `None`
    /// and keep its previous cache rather than blanking advertised values.
    #[tokio::test]
    async fn fetch_reads_mock_upstream_and_fails_soft() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let body = serde_json::to_string(&serde_json::json!({"data": [
            {"id": "model-a", "context_size": 1048576, "max_output_tokens": 131072,
             "features": ["function-calling", "reasoning"],
             "input_modalities": ["text", "image"]},
            {"id": "model-b", "object": "model"}
        ]}))
        .unwrap();
        tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 8192];
            let _ = stream.read(&mut buf).await;
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = stream.write_all(response.as_bytes()).await;
        });

        let client = reqwest::Client::new();
        let base = reqwest::Url::parse(&format!("http://{addr}/v1/")).unwrap();
        let models = vec![
            "model-a".to_string(),
            "model-b".to_string(),
            "other".to_string(),
        ];
        let fetched = fetch_provider_models(
            &client,
            "prov",
            &base,
            ApiFormat::Openai,
            "key",
            None,
            &models,
        )
        .await
        .expect("mock upstream must be read");
        assert_eq!(fetched.len(), 1, "unconfigured ids must be filtered out");
        let meta = &fetched["model-a"];
        assert_eq!(meta.context_length, Some(1048576));
        assert_eq!(meta.max_output_tokens, Some(131072));
        assert_eq!(meta.tools, Some(true));
        assert_eq!(meta.vision, Some(true));
        assert_eq!(meta.reasoning, Some(true));

        // Unreachable upstream (closed port): soft failure, not an error.
        let dead = reqwest::Url::parse("http://127.0.0.1:9/v1/").unwrap();
        assert!(fetch_provider_models(
            &client,
            "prov",
            &dead,
            ApiFormat::Openai,
            "key",
            None,
            &models,
        )
        .await
        .is_none());
    }
}
