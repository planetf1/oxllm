use crate::error::{OxllmError, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub otel_endpoint: String,
    #[serde(default = "default_upstream_timeout")]
    pub upstream_timeout_secs: u64,
    #[serde(default = "default_bind_family")]
    pub bind_family: String,
    /// Inbound API keys. When non-empty, requests to the public /v1/* routes
    /// must present `Authorization: Bearer <key>` matching one of these;
    /// admin routes remain localhost-only regardless. Keys are compared in
    /// constant time. An empty list (default) keeps the proxy open.
    #[serde(default)]
    pub api_keys: Vec<String>,
    /// Header inspected for the routing session key (default
    /// "x-session-id"; the request body's `prompt_cache_key` field is the
    /// fallback). Sessions stick to one provider while it stays healthy, so
    /// upstream prefix caches stay warm. Set to "" to disable header-based
    /// affinity.
    #[serde(default = "default_session_affinity_header")]
    pub session_affinity_header: String,
    /// How long a session pin survives without traffic (seconds).
    #[serde(default = "default_session_affinity_ttl_secs")]
    pub session_affinity_ttl_secs: u64,
    /// Maximum number of concurrent session pins.
    #[serde(default = "default_session_affinity_capacity")]
    pub session_affinity_capacity: usize,
    /// How long a Responses API id stays pinned to the provider that
    /// created it (seconds). Default 30 days, OpenAI's default retention.
    #[serde(default = "default_response_affinity_ttl_secs")]
    pub response_affinity_ttl_secs: u64,
    /// Maximum number of Responses API ids tracked (LRU beyond that).
    #[serde(default = "default_response_affinity_capacity")]
    pub response_affinity_capacity: usize,
    /// Consecutive failures before a provider's circuit opens.
    #[serde(default = "default_circuit_failure_threshold")]
    pub circuit_failure_threshold: u32,
    /// Base cooldown (seconds) when a circuit opens; doubles for each
    /// failure beyond the threshold.
    #[serde(default = "default_circuit_base_cooldown_secs")]
    pub circuit_base_cooldown_secs: u64,
    /// Rate-limit cooldown (seconds) applied when a 429 carries no
    /// `Retry-After` header.
    #[serde(default = "default_rate_limit_fallback_secs")]
    pub rate_limit_fallback_secs: u64,
    /// Deadline (seconds) for graceful shutdown after SIGTERM/SIGINT:
    /// in-flight requests are drained until it expires, then the process
    /// exits anyway. `0` waits indefinitely.
    #[serde(default = "default_shutdown_timeout_secs")]
    pub shutdown_timeout_secs: u64,
    /// Maximum accepted HTTP request body size in bytes. Large LLM
    /// contexts (whole-session agent prompts, base64 attachments) are
    /// routinely many MiB, past axum's 2 MiB default, which rejected them
    /// with `413 Failed to buffer the request body` before routing ever
    /// saw the request. `0` disables the limit. Applies at startup.
    #[serde(default = "default_max_body_bytes")]
    pub max_body_bytes: usize,
    /// Whether the daemon watches the config file and hot-reloads on
    /// change. Disable on flash-storage edge targets or to make reloads
    /// strictly manual (SIGHUP / POST /reload).
    #[serde(default = "default_watch_config")]
    pub watch_config: bool,
    /// How many recent request records the daemon keeps in memory for
    /// /status and `oxllm tail` (metadata only, ~200 bytes each). `0`
    /// disables recording. Applies at startup.
    #[serde(default = "default_request_log_capacity")]
    pub request_log_capacity: usize,
    /// Virtual model that serves requests naming an unknown model, instead
    /// of returning 400. `None` (default) keeps unknown models an error.
    #[serde(default)]
    pub default_model: Option<String>,
}

/// Wire format a provider speaks. Requests only route to providers whose
/// format matches the inbound endpoint: the OpenAI routes use `openai`,
/// `/v1/messages` uses `anthropic`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ApiFormat {
    /// OpenAI-style (`Authorization: Bearer`, `chat/completions`, ...).
    #[default]
    Openai,
    /// Anthropic Messages (`x-api-key`, `anthropic-version`, `messages`).
    Anthropic,
}

impl ApiFormat {
    /// The config-file spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            ApiFormat::Openai => "openai",
            ApiFormat::Anthropic => "anthropic",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderConfig {
    pub name: String,
    pub enabled: bool,
    pub base_url: String,
    pub api_key: String,
    pub models: Vec<String>,
    /// Optional per-provider timeout override (seconds) for connecting and
    /// receiving upstream headers. Falls back to `server.upstream_timeout_secs`.
    #[serde(default)]
    pub upstream_timeout_secs: Option<u64>,
    /// Optional relative cost weight per 1M output tokens, used by the
    /// `cheapest` routing policy. Absent means "no cost signal" and such
    /// providers are treated as free.
    #[serde(default)]
    pub cost_per_mtok: Option<f64>,
    /// Wire format the upstream speaks (`"openai"` default, or
    /// `"anthropic"`). Selects the upstream path and auth headers, and which
    /// inbound routes may use this provider.
    #[serde(default)]
    pub api: ApiFormat,
    /// Per-provider override of `server.circuit_failure_threshold`.
    #[serde(default)]
    pub circuit_failure_threshold: Option<u32>,
    /// Per-provider override of `server.circuit_base_cooldown_secs`.
    #[serde(default)]
    pub circuit_base_cooldown_secs: Option<u64>,
    /// Streaming requests only: give up on this provider if response
    /// headers have not arrived within this many seconds, and fail over.
    /// Catches a hung endpoint far sooner than the total
    /// `upstream_timeout_secs`. Not applied to non-streaming requests,
    /// whose headers arrive only after the whole generation.
    #[serde(default)]
    pub first_byte_timeout_secs: Option<u64>,
    /// OpenAI-format only: send `api_key` raw in this header instead of
    /// `Authorization: Bearer` (e.g. `"X-Api-Key"` for gateways that reject Bearer).
    #[serde(default)]
    pub auth_header: Option<String>,
    /// Static headers sent on every upstream request to this provider
    /// (`headers = { "HTTP-Referer" = "https://example.com" }`). They are
    /// applied last and replace any same-named header oxllm would otherwise
    /// send, so exactly one value reaches the upstream. `${VAR}` expansion
    /// comes from the whole-file expansion done at load. Naming the
    /// credential header (`Authorization`, `x-api-key` or the `auth_header`)
    /// is an error: use `auth_header` for where the key
    /// goes.
    #[serde(default)]
    pub headers: HashMap<String, String>,
    /// Which client request headers reach this provider. Unset (default):
    /// every `x-*` header except those oxllm owns (`x-api-key`,
    /// `x-oxllm-*`, `x-forwarded-*`, `x-real-ip`). A list: exactly these
    /// headers, and nothing else (an empty list forwards none). Names
    /// oxllm owns, framing headers and the provider's credential header are
    /// rejected at load.
    #[serde(default)]
    pub forward_client_headers: Option<Vec<String>>,
}

/// A provider's parsed header configuration. Built once, at config
/// validation and at state build, so requests do no per-call parsing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UpstreamHeaders {
    /// Static provider headers, values marked sensitive so `Debug` and the
    /// HTTP client's logging never print them.
    pub custom: reqwest::header::HeaderMap,
    /// `None`: the default `x-*` passthrough. `Some`: the exact allowlist.
    pub forward: Option<Vec<reqwest::header::HeaderName>>,
}

/// Headers oxllm owns: never forwarded from a client, whatever the
/// configuration says. `x-api-key` and `authorization` are the proxy's own
/// inbound credentials, `x-oxllm-*` routing hints, and `x-forwarded-*` /
/// `x-real-ip` describe the client's network path, not the vendor's.
pub fn is_proxy_owned_header(name: &str) -> bool {
    matches!(
        name,
        "authorization" | "proxy-authorization" | "x-api-key" | "x-real-ip"
    ) || name.starts_with("x-oxllm-")
        || name.starts_with("x-forwarded-")
}

/// Headers describing the connection or message framing: oxllm (via the
/// HTTP client) sets them itself, so configuring one would corrupt the
/// request.
fn is_framing_header(name: &str) -> bool {
    matches!(
        name,
        "host"
            | "content-length"
            | "content-type"
            | "transfer-encoding"
            | "connection"
            | "keep-alive"
            | "proxy-connection"
            | "te"
            | "trailer"
            | "upgrade"
    )
}

impl ProviderConfig {
    /// Whether `name` (lower-case) is a header a provider's key travels in:
    /// `Authorization` and `x-api-key` whatever the format, plus the
    /// configured `auth_header`. Naming one in `headers` would send a second
    /// credential, so it is an error: `auth_header` is the one way to say
    /// where the key goes.
    fn is_credential_header(&self, name: &str) -> bool {
        name == "authorization"
            || name == "x-api-key"
            || self
                .auth_header
                .as_deref()
                .is_some_and(|h| h.eq_ignore_ascii_case(name))
    }

    /// Parses and checks `headers` and `forward_client_headers`. Errors name
    /// the provider and header but never echo a value, which may be a secret.
    pub fn upstream_headers(&self) -> std::result::Result<UpstreamHeaders, String> {
        use reqwest::header::{HeaderMap, HeaderName, HeaderValue};

        let mut custom = HeaderMap::new();
        for (raw_name, raw_value) in &self.headers {
            let name = HeaderName::from_bytes(raw_name.as_bytes()).map_err(|_| {
                format!(
                    "Provider '{}': headers entry '{}' is not a valid HTTP header name",
                    self.name, raw_name
                )
            })?;
            if is_framing_header(name.as_str()) {
                return Err(format!(
                    "Provider '{}': headers entry '{}' is set by oxllm itself and cannot be configured",
                    self.name, raw_name
                ));
            }
            if self.is_credential_header(name.as_str()) {
                return Err(format!(
                    "Provider '{}': headers entry '{}' is a credential header; \
                     oxllm sends api_key itself, and auth_header sets which header carries it",
                    self.name, raw_name
                ));
            }
            let mut value = HeaderValue::from_str(raw_value).map_err(|_| {
                format!(
                    "Provider '{}': headers entry '{}' has a value that is not a valid HTTP header value",
                    self.name, raw_name
                )
            })?;
            value.set_sensitive(true);
            if custom.insert(name, value).is_some() {
                return Err(format!(
                    "Provider '{}': headers entry '{}' duplicates another entry that differs only in case",
                    self.name, raw_name
                ));
            }
        }

        let forward = match &self.forward_client_headers {
            None => None,
            Some(list) => {
                let mut names: Vec<HeaderName> = Vec::with_capacity(list.len());
                for raw in list {
                    let name = HeaderName::from_bytes(raw.as_bytes()).map_err(|_| {
                        format!(
                            "Provider '{}': forward_client_headers entry '{}' is not a valid HTTP header name",
                            self.name, raw
                        )
                    })?;
                    let n = name.as_str();
                    if is_proxy_owned_header(n)
                        || is_framing_header(n)
                        || self.is_credential_header(n)
                    {
                        return Err(format!(
                            "Provider '{}': forward_client_headers entry '{}' cannot be forwarded (oxllm owns it, it is a framing header, or it is the credential header)",
                            self.name, raw
                        ));
                    }
                    if !names.contains(&name) {
                        names.push(name);
                    }
                }
                Some(names)
            },
        };
        Ok(UpstreamHeaders { custom, forward })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VirtualModelTarget {
    /// Provider for a leaf target. Empty when `virtual` is set.
    #[serde(default)]
    pub provider: String,
    /// Upstream model name for a leaf target. Empty when `virtual` is set.
    #[serde(default)]
    pub model: String,
    /// Instead of `provider`/`model`: the name of another virtual model
    /// whose targets are spliced in here, in their own order. Resolved once
    /// at state-build time; cycles are rejected by validation. A `priority`
    /// on a reference applies to the whole group. `weight` is not allowed
    /// on a reference.
    #[serde(rename = "virtual", default)]
    pub virtual_ref: Option<String>,
    /// Routing preference within one virtual model: lower wins. Targets
    /// without a priority keep their configured order, after all targets
    /// that have one. Absent everywhere, this reproduces the historical
    /// strict array-order semantics.
    #[serde(default)]
    pub priority: Option<u32>,
    /// Proportional load sharing within one priority tier under the default
    /// policy: per request, candidates carrying a weight are drawn as a
    /// lottery with probability proportional to it. Ignored by the
    /// `fastest` and `cheapest` policies.
    #[serde(default)]
    pub weight: Option<u32>,
}

/// Routing policy for one virtual model. Omitted virtual models keep strict
/// configuration order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum PolicyConfig {
    /// Strict configuration order (default): deterministic, and the circuit
    /// breaker still skips unhealthy providers.
    #[default]
    Priority,
    /// Lowest measured EWMA time-to-first-byte first, with hysteresis so a
    /// near-tie does not flap and periodic exploration so a demoted provider
    /// can win its place back.
    Fastest,
    /// Lowest cost per 1M output tokens first; latency breaks ties. Providers
    /// without a configured cost are treated as free.
    Cheapest,
    /// Classify the request with a decision model (System One) and route to
    /// the virtual model mapped to the winning outcome. The per-model
    /// payload lives in the `[decision.<name>]` table.
    Decision,
}

/// The classification question sent to the decision model. Typed (not a raw
/// map) so `deny_unknown_fields` catches typos, while `criteria` stays a
/// `serde_json::Map`: key order is load-bearing for the decision, and the
/// workspace builds serde_json with `preserve_order` to keep it.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionQuestion {
    /// Instruction line for the judge.
    pub instructions: String,
    /// Outcome name -> description. Order is load-bearing: never re-serialise
    /// through a sorted map.
    pub criteria: serde_json::Map<String, serde_json::Value>,
}

fn default_decision_timeout_ms() -> u64 {
    1500
}

fn default_decision_max_chars() -> usize {
    8000
}

fn default_decision_context_tags() -> Vec<String> {
    [
        "context".to_string(),
        "system-reminder".to_string(),
        "memory".to_string(),
    ]
    .to_vec()
}

fn default_decision_hysteresis_margin() -> f64 {
    0.2
}

/// Per-virtual-model payload for `policy = "decision"`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionConfig {
    /// Virtual model whose provider pool serves the /v1/systemone judge
    /// call. Must not itself be a decision virtual model.
    pub judge: String,
    /// Outcome used whenever the judge cannot decide: the uncertainty
    /// bucket. Must be one of `outcomes` and must not be a decision model.
    pub fallback: String,
    /// Outcome name -> virtual model.
    pub outcomes: HashMap<String, String>,
    /// The classification question. Its `criteria` keys must be exactly the
    /// `outcomes` keys.
    pub question: DecisionQuestion,
    /// Judge budget per decision hop. Sub-second, hence milliseconds
    /// against the repo's `_secs` convention.
    #[serde(default = "default_decision_timeout_ms")]
    pub timeout_ms: u64,
    /// Cap on the user text sent to the judge (Unicode scalar values; head
    /// and tail kept when truncated).
    #[serde(default = "default_decision_max_chars")]
    pub max_chars: usize,
    /// XML tag names whose matched pairs are stripped from the judged text
    /// (injected context blocks: memories, reminders).
    #[serde(default = "default_decision_context_tags")]
    pub context_tags: Vec<String>,
    /// Tie-break preference among tied outcomes. Defaults to the fallback
    /// outcome first, then criteria order. Must be a duplicate-free subset
    /// of the outcome names.
    #[serde(default)]
    pub tie_break: Vec<String>,
    /// A challenger outcome must beat the incumbent by this probability
    /// margin before a session switches (prompt-cache switch cost). `0`
    /// disables. Size scaling is deferred; the reserved
    /// `[decision.<n>.hysteresis]` table is rejected as unsupported.
    #[serde(default = "default_decision_hysteresis_margin")]
    pub hysteresis_margin: f64,
    /// Sampling temperature sent with the judge request (top-level
    /// `temperature`, as llama.cpp and vLLM accept on /v1/systemone).
    /// The judge's probability peakedness decides whether high
    /// `min_probability` bars are reachable; this tunes it without a
    /// provider-level setting that would also affect chat traffic.
    /// Absent means no field is sent.
    #[serde(default)]
    pub temperature: Option<f64>,
    /// Per-outcome bars: a winning outcome below its bar degrades to the
    /// fallback. Keys must be outcome names.
    #[serde(default)]
    pub min_probability: HashMap<String, f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub server: ServerConfig,
    pub providers: Vec<ProviderConfig>,
    pub virtual_models: HashMap<String, Vec<VirtualModelTarget>>,
    /// Optional per-virtual-model routing policy, e.g.
    /// ```toml
    /// [policies]
    /// my-model = "fastest"
    /// ```
    #[serde(default)]
    pub policies: HashMap<String, PolicyConfig>,
    /// Per-virtual-model payload for `policy = "decision"`, e.g.
    /// ```toml
    /// [policies]
    /// auto = "decision"
    /// [decision.auto]
    /// judge = "judge"
    /// ```
    #[serde(default)]
    pub decision: HashMap<String, DecisionConfig>,
    /// Client-facing model name aliases, e.g.
    /// ```toml
    /// [aliases]
    /// gpt-4o = "router-small"
    /// ```
    /// Lets unmodified OpenAI clients address virtual models by the names
    /// they were built with. Targets must be defined virtual models.
    #[serde(default)]
    pub aliases: HashMap<String, String>,
}

impl Config {
    /// Loads a TOML configuration file and expands environment variables of style `${VAR_NAME}`.
    pub fn load_from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let content = fs::read_to_string(path)
            .map_err(|e| OxllmError::ConfigLoad(format!("Failed to read config file: {}", e)))?;

        let expanded = expand_env_vars(&content)?;
        let config: Config = toml::from_str(&expanded)?;
        Ok(config)
    }

    /// Validates the configuration syntax and cross-references virtual models with defined providers.
    pub fn validate(&self) -> Result<()> {
        let provider_map: HashMap<&str, &ProviderConfig> = self
            .providers
            .iter()
            .map(|p| (p.name.as_str(), p))
            .collect();

        // 1. Validate that at least one provider is configured
        if self.providers.is_empty() {
            return Err(OxllmError::ConfigLoad(
                "At least one provider must be defined".into(),
            ));
        }

        // 1b. Decision tables first: their errors are more actionable than
        // the generic "no targets" the empty decision entry would hit.
        self.check_decision_config()?;
        for warning in self.decision_coverage_warnings() {
            tracing::warn!("{warning}");
        }

        // 2. Validate that virtual models target existing, enabled providers
        for (vm_name, targets) in &self.virtual_models {
            let is_decision = self.policies.get(vm_name) == Some(&PolicyConfig::Decision);
            if targets.is_empty() && !is_decision {
                return Err(OxllmError::ConfigLoad(format!(
                    "Virtual model '{}' has no targets configured",
                    vm_name
                )));
            }
            if !targets.is_empty() && is_decision {
                return Err(OxllmError::ConfigLoad(format!(
                    "Decision virtual model '{}' has provider targets; they would \
                     never be used. Remove them, or drop the decision policy",
                    vm_name
                )));
            }

            for target in targets {
                if let Some(reference) = &target.virtual_ref {
                    if !target.provider.is_empty() || !target.model.is_empty() {
                        return Err(OxllmError::ConfigLoad(format!(
                            "Virtual model '{}' target references virtual model '{}' \
                             and also sets provider/model; use one or the other",
                            vm_name, reference
                        )));
                    }
                    if target.weight.is_some() {
                        return Err(OxllmError::ConfigLoad(format!(
                            "Virtual model '{}' target references virtual model '{}' \
                             with a weight; weights apply to provider targets, not groups",
                            vm_name, reference
                        )));
                    }
                    continue;
                }
                if target.provider.is_empty() || target.model.is_empty() {
                    return Err(OxllmError::ConfigLoad(format!(
                        "Virtual model '{}' has a target without provider and model \
                         (or `virtual = \"<name>\"`)",
                        vm_name
                    )));
                }
                match provider_map.get(target.provider.as_str()) {
                    Some(provider) => {
                        if !provider.enabled {
                            // Warn or skip: we allow referencing disabled providers,
                            // but the virtual model resolution loop will bypass them.
                        }
                    },
                    None => {
                        return Err(OxllmError::ConfigLoad(format!(
                            "Virtual model '{}' targets undefined provider '{}'",
                            vm_name, target.provider
                        )));
                    },
                }
            }
        }

        // 2b. Virtual-model references: defined, acyclic, bounded depth
        self.check_virtual_model_references()?;

        // 3. Aliases must point at defined virtual models
        for (alias, target) in &self.aliases {
            if !self.virtual_models.contains_key(target) {
                return Err(OxllmError::ConfigLoad(format!(
                    "Alias '{}' targets undefined virtual model '{}'",
                    alias, target
                )));
            }
        }

        // 4. The default model, when set, must be a defined virtual model
        if let Some(default) = &self.server.default_model {
            if !self.virtual_models.contains_key(default) {
                return Err(OxllmError::ConfigLoad(format!(
                    "server.default_model '{}' is not a defined virtual model",
                    default
                )));
            }
        }

        // 5. Circuit tuning sanity
        if self.server.circuit_failure_threshold == 0 {
            return Err(OxllmError::ConfigLoad(
                "server.circuit_failure_threshold must be at least 1".into(),
            ));
        }

        // 5b. Per-provider tuning sanity
        for p in &self.providers {
            if p.circuit_failure_threshold == Some(0) {
                return Err(OxllmError::ConfigLoad(format!(
                    "Provider '{}': circuit_failure_threshold must be at least 1",
                    p.name
                )));
            }
            if p.first_byte_timeout_secs == Some(0) {
                return Err(OxllmError::ConfigLoad(format!(
                    "Provider '{}': first_byte_timeout_secs must be at least 1",
                    p.name
                )));
            }
            if let Some(h) = &p.auth_header {
                if p.api != ApiFormat::Openai {
                    return Err(OxllmError::ConfigLoad(format!(
                        "Provider '{}': auth_header applies only to api = \"openai\"",
                        p.name
                    )));
                }
                if reqwest::header::HeaderName::from_bytes(h.as_bytes()).is_err() {
                    return Err(OxllmError::ConfigLoad(format!(
                        "Provider '{}': auth_header '{}' is not a valid HTTP header name",
                        p.name, h
                    )));
                }
            }
            p.upstream_headers().map_err(OxllmError::ConfigLoad)?;
        }

        // 6. Weights must be positive
        for (vm_name, targets) in &self.virtual_models {
            for target in targets {
                if target.weight == Some(0) {
                    return Err(OxllmError::ConfigLoad(format!(
                        "Virtual model '{}' target for provider '{}' has weight 0; \
                         weights must be at least 1",
                        vm_name, target.provider
                    )));
                }
            }
        }

        Ok(())
    }
}

/// Maximum nesting of virtual-model references (a -> b -> c is depth 3).
pub const MAX_VIRTUAL_MODEL_DEPTH: usize = 16;

/// Most decision virtual models one request may traverse, counting nodes.
pub const MAX_DECISION_DEPTH: usize = 3;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mark {
    InProgress,
    Done,
}

impl Config {
    /// Cross-checks every `[decision.<name>]` table against the policies,
    /// virtual models, providers and the other decision tables: pairing,
    /// defined targets, key-set agreement, numeric ranges, judge pool
    /// usability, decision-chain depth and `virtual =` splicing.
    pub fn check_decision_config(&self) -> Result<()> {
        let is_decision = |name: &str| self.policies.get(name) == Some(&PolicyConfig::Decision);
        let require_vm = |name: &str, what: &str| -> Result<()> {
            if !self.virtual_models.contains_key(name) {
                return Err(OxllmError::ConfigLoad(format!(
                    "{} '{}' is not a defined virtual model (aliases are not \
                     resolved here)",
                    what, name
                )));
            }
            Ok(())
        };

        // Policy <-> table pairing, in both directions.
        for (name, policy) in &self.policies {
            if *policy == PolicyConfig::Decision && !self.decision.contains_key(name) {
                return Err(OxllmError::ConfigLoad(format!(
                    "policies.{} = \"decision\" requires a [decision.{}] table",
                    name, name
                )));
            }
        }
        let mut names: Vec<&String> = self.decision.keys().collect();
        names.sort_unstable();
        for name in &names {
            let cfg = &self.decision[*name];
            if !is_decision(name) {
                return Err(OxllmError::ConfigLoad(format!(
                    "[decision.{}] requires policies.{} = \"decision\"",
                    name, name
                )));
            }
            match self.virtual_models.get(*name) {
                None => {
                    return Err(OxllmError::ConfigLoad(format!(
                        "Decision virtual model '{}' needs an (empty) entry under \
                         [virtual_models]: add `{} = []`",
                        name, name
                    )));
                },
                Some(targets) if !targets.is_empty() => {
                    return Err(OxllmError::ConfigLoad(format!(
                        "Decision virtual model '{}' has provider targets; they would \
                         never be used",
                        name
                    )));
                },
                _ => {},
            }

            require_vm(&cfg.judge, "Decision judge")?;
            if cfg.judge == **name {
                return Err(OxllmError::ConfigLoad(format!(
                    "Decision virtual model '{}' uses itself as the judge",
                    name
                )));
            }
            if is_decision(&cfg.judge) {
                return Err(OxllmError::ConfigLoad(format!(
                    "Decision judge '{}' must not itself be a decision virtual model",
                    cfg.judge
                )));
            }
            for (outcome, target) in &cfg.outcomes {
                require_vm(target, &format!("Decision outcome '{}'", outcome))?;
                if is_decision(target) {
                    tracing::warn!(
                        "Decision outcome '{}.{}' targets decision virtual model \
                         '{}'; chat traffic can reach the judge pool through it",
                        name,
                        outcome,
                        target
                    );
                }
            }
            let fallback_target = cfg.outcomes.get(&cfg.fallback).ok_or_else(|| {
                OxllmError::ConfigLoad(format!(
                    "Decision fallback '{}' is not one of the outcomes of '{}'",
                    cfg.fallback, name
                ))
            })?;
            if is_decision(fallback_target) {
                return Err(OxllmError::ConfigLoad(format!(
                    "Decision fallback '{}' of '{}' must not be a decision virtual \
                     model: the degraded path must terminate",
                    cfg.fallback, name
                )));
            }

            // Criteria keys are exactly the outcome names, and every value a
            // sane string.
            let mut criteria: Vec<&String> = cfg.question.criteria.keys().collect();
            criteria.sort_unstable();
            let mut outcomes: Vec<&String> = cfg.outcomes.keys().collect();
            outcomes.sort_unstable();
            if criteria != outcomes {
                return Err(OxllmError::ConfigLoad(format!(
                    "Decision '{}' criteria keys and outcomes must match exactly; \
                     got criteria [{}] and outcomes [{}]",
                    name,
                    criteria
                        .iter()
                        .map(|s| s.as_str())
                        .collect::<Vec<_>>()
                        .join(", "),
                    outcomes
                        .iter()
                        .map(|s| s.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )));
            }
            for (outcome, value) in &cfg.question.criteria {
                let text = value.as_str().unwrap_or("");
                if text.is_empty() || text.contains('<') || text.contains('>') {
                    return Err(OxllmError::ConfigLoad(format!(
                        "Decision '{}' criteria '{}' must be a non-empty string \
                         without '<' or '>'",
                        name, outcome
                    )));
                }
            }

            // tie_break: duplicate-free subset of the outcome names.
            let outcome_set: std::collections::HashSet<&String> = cfg.outcomes.keys().collect();
            let mut seen = std::collections::HashSet::new();
            for candidate in &cfg.tie_break {
                if !outcome_set.contains(candidate) {
                    return Err(OxllmError::ConfigLoad(format!(
                        "Decision '{}' tie_break entry '{}' is not an outcome",
                        name, candidate
                    )));
                }
                if !seen.insert(candidate) {
                    return Err(OxllmError::ConfigLoad(format!(
                        "Decision '{}' tie_break contains '{}' twice",
                        name, candidate
                    )));
                }
            }

            for (outcome, bar) in &cfg.min_probability {
                if !outcome_set.contains(outcome) {
                    return Err(OxllmError::ConfigLoad(format!(
                        "Decision '{}' min_probability key '{}' is not an outcome",
                        name, outcome
                    )));
                }
                if !(0.0..=1.0).contains(bar) {
                    return Err(OxllmError::ConfigLoad(format!(
                        "Decision '{}' min_probability for '{}' must be within [0,1]",
                        name, outcome
                    )));
                }
            }
            if !(0.0..=1.0).contains(&cfg.hysteresis_margin) {
                return Err(OxllmError::ConfigLoad(format!(
                    "Decision '{}' hysteresis_margin must be within [0,1]",
                    name
                )));
            }
            if let Some(temperature) = cfg.temperature {
                if !(0.0..=2.0).contains(&temperature) {
                    return Err(OxllmError::ConfigLoad(format!(
                        "Decision '{}' temperature must be within [0,2]",
                        name
                    )));
                }
            }
            if !(1..=10_000).contains(&cfg.timeout_ms) {
                return Err(OxllmError::ConfigLoad(format!(
                    "Decision '{}' timeout_ms must be within 1..=10000",
                    name
                )));
            }
            if cfg.max_chars == 0 || cfg.max_chars > 200_000 {
                return Err(OxllmError::ConfigLoad(format!(
                    "Decision '{}' max_chars must be within 1..=200000",
                    name
                )));
            }
            for tag in &cfg.context_tags {
                if tag.is_empty()
                    || tag.contains('<')
                    || tag.contains('>')
                    || tag.chars().any(char::is_whitespace)
                {
                    return Err(OxllmError::ConfigLoad(format!(
                        "Decision '{}' context_tags entries must be non-empty tag \
                         names without '<', '>' or whitespace",
                        name
                    )));
                }
            }

            // The judge pool must actually serve the systemone call.
            let flattened = self.flatten_virtual_models()?;
            let leaves = flattened.get(&cfg.judge).cloned().unwrap_or_default();
            let mut usable = false;
            let mut slowest_timeout = 0u64;
            for leaf in &leaves {
                if let Some(provider) = self.providers.iter().find(|p| p.name == leaf.provider) {
                    if provider.enabled && provider.api == ApiFormat::Openai {
                        usable = true;
                        slowest_timeout = slowest_timeout.max(
                            provider
                                .upstream_timeout_secs
                                .unwrap_or(self.server.upstream_timeout_secs),
                        );
                    }
                }
            }
            if !usable {
                return Err(OxllmError::ConfigLoad(format!(
                    "Decision judge '{}' has no enabled provider with api = \"openai\"; \
                     the systemone call needs one",
                    cfg.judge
                )));
            }
            // Effective-timeout formula: a judge is bounded by its reqwest
            // per-request timeout (the slowest enabled OpenAI provider in
            // its pool, in seconds), not by timeout_ms - the decision wait
            // times out while the attempt keeps running. Warn when that
            // bound is far above the decision budget: integer math, the
            // threshold is 4 * timeout_ms / 1000 + 1 seconds.
            if slowest_timeout > 4 * cfg.timeout_ms / 1000 + 1 {
                tracing::warn!(
                    "Decision judge '{}' effective upstream timeout ({}s) is far \
                     above timeout_ms ({}ms): a hung judge stalls every new turn \
                     for that long. Use a dedicated provider entry with a short \
                     upstream_timeout_secs",
                    cfg.judge,
                    slowest_timeout,
                    cfg.timeout_ms
                );
            }
        }

        // Decision chains: acyclic, at most MAX_DECISION_DEPTH decision models.
        self.check_decision_chains()?;

        // A decision virtual model has no static targets to splice.
        for (vm_name, targets) in &self.virtual_models {
            for target in targets {
                if let Some(reference) = &target.virtual_ref {
                    if is_decision(reference) {
                        return Err(OxllmError::ConfigLoad(format!(
                            "Virtual model '{}' references decision virtual model \
                             '{}' with `virtual =`; a decision model has no static \
                             targets to splice",
                            vm_name, reference
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// Per-format coverage of every outcome pool of every decision model:
    /// one warning string per (decision, outcome, api) with no enabled
    /// provider. Pure, so it is unit-testable; `validate` logs each entry
    /// as a load-time warning. Not an error: a router may legitimately
    /// serve only one client format (the request path degrades to the
    /// fallback outcome with reason `outcome_unavailable`).
    ///
    /// An outcome that points at another decision model is followed into
    /// the inner router's outcomes and the real leaves are reported, with
    /// the inner router named (`complex -> inner docs (prose)`): skipping it
    /// would hide exactly the nested gap an operator needs to see. A visited
    /// set guards the recursion; validation already rejects cycles and caps
    /// decision chains, so it is belt and braces.
    pub fn decision_coverage_warnings(&self) -> Vec<String> {
        let flattened = match self.flatten_virtual_models() {
            Ok(f) => f,
            Err(_) => return Vec::new(), // reported by the reference check
        };
        let mut warnings = Vec::new();
        let mut names: Vec<&String> = self.decision.keys().collect();
        names.sort_unstable();
        for name in names {
            let mut visited = vec![name.clone()];
            self.collect_coverage_warnings(
                &flattened,
                &self.decision[name],
                None,
                &mut visited,
                &mut warnings,
            );
        }
        warnings
    }

    /// `visited[0]` is the top-level decision model being reported; the rest
    /// is the chain of nested routers followed to reach `cfg`.
    fn collect_coverage_warnings(
        &self,
        flattened: &HashMap<String, Vec<VirtualModelTarget>>,
        cfg: &DecisionConfig,
        prefix: Option<&str>,
        visited: &mut Vec<String>,
        warnings: &mut Vec<String>,
    ) {
        let decision = visited[0].clone();
        let mut outcomes: Vec<(&String, &String)> = cfg.outcomes.iter().collect();
        outcomes.sort_unstable();
        for (outcome, vm) in outcomes {
            let label = match prefix {
                None => outcome.clone(),
                Some(p) => format!("{p} ({outcome})"),
            };
            if let Some(inner) = self.decision.get(vm) {
                if !visited.contains(vm) {
                    visited.push(vm.clone());
                    let inner_prefix = format!("{label} -> inner {vm}");
                    self.collect_coverage_warnings(
                        flattened,
                        inner,
                        Some(&inner_prefix),
                        visited,
                        warnings,
                    );
                    visited.pop();
                }
                continue;
            }
            let leaves = flattened.get(vm).cloned().unwrap_or_default();
            for api in [ApiFormat::Openai, ApiFormat::Anthropic] {
                let covered = leaves.iter().any(|leaf| {
                    self.providers
                        .iter()
                        .any(|p| p.name == leaf.provider && p.enabled && p.api == api)
                });
                if !covered {
                    // A nested gap degrades to the INNER router's fallback
                    // (the inner hop runs its own coverage check); a
                    // top-level gap degrades to this router's own.
                    let whose = if prefix.is_some() {
                        "the inner router's fallback outcome"
                    } else {
                        "the fallback outcome"
                    };
                    warnings.push(format!(
                        "decision '{}' outcome '{}' (virtual model '{}') has no \
                         enabled provider with api = \"{}\"; requests on that format \
                         degrade to {}",
                        decision,
                        label,
                        vm,
                        api.as_str(),
                        whose
                    ));
                }
            }
        }
    }

    /// Decision chains (`auto -> complex -> …` through outcome targets):
    /// acyclic, and at most [`MAX_DECISION_DEPTH`] decision virtual models
    /// deep. Counts decision *nodes*, so a chain of three decision models
    /// passes and four rejects.
    fn check_decision_chains(&self) -> Result<()> {
        let mut roots: Vec<&String> = self.decision.keys().collect();
        roots.sort_unstable();
        for root in roots {
            let mut path: Vec<&str> = Vec::new();
            self.visit_decision_chain(root, &mut path)?;
        }
        Ok(())
    }

    fn visit_decision_chain<'a>(&'a self, name: &'a str, path: &mut Vec<&'a str>) -> Result<()> {
        if let Some(start) = path.iter().position(|n| *n == name) {
            let mut cycle: Vec<&str> = path[start..].to_vec();
            cycle.push(name);
            return Err(OxllmError::ConfigLoad(format!(
                "Decision outcomes form a cycle: {}",
                cycle.join(" -> ")
            )));
        }
        let Some(cfg) = self.decision.get(name) else {
            return Ok(());
        };
        if path.len() >= MAX_DECISION_DEPTH {
            let mut chain: Vec<&str> = path.clone();
            chain.push(name);
            return Err(OxllmError::ConfigLoad(format!(
                "Decision chain nests deeper than {} decision virtual models: {}",
                MAX_DECISION_DEPTH,
                chain.join(" -> ")
            )));
        }
        path.push(name);
        let mut targets: Vec<&String> = cfg.outcomes.values().collect();
        targets.sort_unstable();
        for target in targets {
            self.visit_decision_chain(target, path)?;
        }
        path.pop();
        Ok(())
    }

    /// Rejects undefined references, cycles (naming the full path, e.g.
    /// `a -> b -> c -> a`) and nesting deeper than
    /// [`MAX_VIRTUAL_MODEL_DEPTH`]. Depth-first search with three-colour
    /// marking; the depth guard fires before recursion can get deep, so a
    /// hostile chain cannot overflow the stack. Roots are visited in sorted
    /// order so the reported error is deterministic.
    pub fn check_virtual_model_references(&self) -> Result<()> {
        let mut marks: HashMap<&str, Mark> = HashMap::new();
        let mut roots: Vec<&str> = self.virtual_models.keys().map(String::as_str).collect();
        roots.sort_unstable();
        for root in roots {
            let mut path: Vec<&str> = Vec::new();
            self.visit_virtual_model(root, &mut marks, &mut path)?;
        }
        Ok(())
    }

    fn visit_virtual_model<'a>(
        &'a self,
        name: &'a str,
        marks: &mut HashMap<&'a str, Mark>,
        path: &mut Vec<&'a str>,
    ) -> Result<()> {
        match marks.get(name) {
            Some(Mark::Done) => return Ok(()),
            Some(Mark::InProgress) => {
                let start = path.iter().position(|n| *n == name).unwrap_or(0);
                let mut cycle: Vec<&str> = path[start..].to_vec();
                cycle.push(name);
                return Err(OxllmError::ConfigLoad(format!(
                    "Virtual model references form a cycle: {}",
                    cycle.join(" -> ")
                )));
            },
            None => {},
        }
        if path.len() >= MAX_VIRTUAL_MODEL_DEPTH {
            let mut chain: Vec<&str> = path.clone();
            chain.push(name);
            return Err(OxllmError::ConfigLoad(format!(
                "Virtual model references nest deeper than {} levels: {}",
                MAX_VIRTUAL_MODEL_DEPTH,
                chain.join(" -> ")
            )));
        }
        marks.insert(name, Mark::InProgress);
        path.push(name);
        for target in self.virtual_models.get(name).into_iter().flatten() {
            if let Some(reference) = target.virtual_ref.as_deref() {
                if !self.virtual_models.contains_key(reference) {
                    return Err(OxllmError::ConfigLoad(format!(
                        "Virtual model '{}' references undefined virtual model '{}'",
                        name, reference
                    )));
                }
                self.visit_virtual_model(reference, marks, path)?;
            }
        }
        path.pop();
        marks.insert(name, Mark::Done);
        Ok(())
    }

    /// Resolves every virtual model to a flat list of leaf (provider, model)
    /// targets. Runs the reference check itself, so it is safe to call
    /// without `validate()`. Order is preserved: a referenced group's own
    /// order stays contiguous, and the reference's `priority` applies to the
    /// whole group (weights inside a nested group are dropped, since a
    /// per-leaf lottery would break the group's order). Models containing
    /// references are de-duplicated on (provider, model), keeping the entry
    /// that sorts first; models without references are returned untouched.
    pub fn flatten_virtual_models(&self) -> Result<HashMap<String, Vec<VirtualModelTarget>>> {
        self.check_virtual_model_references()?;
        let mut memo: HashMap<String, Vec<VirtualModelTarget>> = HashMap::new();
        let names: Vec<String> = self.virtual_models.keys().cloned().collect();
        for name in &names {
            self.flatten_one(name, &mut memo);
        }
        Ok(memo)
    }

    /// Callers guarantee acyclicity and bounded depth via
    /// `check_virtual_model_references`, so this recursion terminates.
    fn flatten_one(
        &self,
        name: &str,
        memo: &mut HashMap<String, Vec<VirtualModelTarget>>,
    ) -> Vec<VirtualModelTarget> {
        if let Some(done) = memo.get(name) {
            return done.clone();
        }
        let targets = self.virtual_models.get(name).cloned().unwrap_or_default();
        let has_reference = targets.iter().any(|t| t.virtual_ref.is_some());
        let mut out: Vec<VirtualModelTarget> = Vec::new();
        for target in targets {
            match target.virtual_ref.clone() {
                None => out.push(target),
                Some(reference) => {
                    let mut group = self.flatten_one(&reference, memo);
                    // Settle the group's internal order before it takes the
                    // reference's single priority, so it stays contiguous.
                    group.sort_by_key(|t| t.priority.unwrap_or(u32::MAX));
                    for mut leaf in group {
                        leaf.priority = target.priority;
                        leaf.weight = None;
                        out.push(leaf);
                    }
                },
            }
        }
        if has_reference {
            out.sort_by_key(|t| t.priority.unwrap_or(u32::MAX));
            let mut seen: std::collections::HashSet<(String, String)> =
                std::collections::HashSet::new();
            out.retain(|t| seen.insert((t.provider.clone(), t.model.clone())));
        }
        memo.insert(name.to_string(), out.clone());
        out
    }
}

fn default_session_affinity_header() -> String {
    "x-session-id".to_string()
}

fn default_session_affinity_ttl_secs() -> u64 {
    900
}

fn default_session_affinity_capacity() -> usize {
    1024
}

fn default_response_affinity_ttl_secs() -> u64 {
    30 * 24 * 3600
}

fn default_response_affinity_capacity() -> usize {
    4096
}

fn default_circuit_failure_threshold() -> u32 {
    3
}

fn default_circuit_base_cooldown_secs() -> u64 {
    60
}

fn default_rate_limit_fallback_secs() -> u64 {
    30
}

fn default_shutdown_timeout_secs() -> u64 {
    30
}

fn default_max_body_bytes() -> usize {
    64 * 1024 * 1024
}

fn default_watch_config() -> bool {
    true
}

fn default_request_log_capacity() -> usize {
    256
}

fn default_upstream_timeout() -> u64 {
    5
}

fn default_bind_family() -> String {
    "ipv4".to_string()
}

/// Helper function to perform Unix shell-style `${VAR_NAME}` environment variable expansions.
#[allow(clippy::while_let_on_iterator)]
pub fn expand_env_vars(raw_content: &str) -> Result<String> {
    let mut expanded = String::new();
    let mut chars = raw_content.char_indices().peekable();

    while let Some((idx, ch)) = chars.next() {
        if ch == '$' {
            if let Some(&(_, '{')) = chars.peek() {
                chars.next(); // Consume '{'

                let mut var_name = String::new();
                let mut found_close = false;

                while let Some((_, var_ch)) = chars.next() {
                    if var_ch == '}' {
                        found_close = true;
                        break;
                    }
                    var_name.push(var_ch);
                }

                if !found_close {
                    return Err(OxllmError::ConfigLoad(format!(
                        "Unclosed environment variable placeholder starting at index {}",
                        idx
                    )));
                }

                // Strictly resolve environment variable
                let val = std::env::var(&var_name)
                    .map_err(|_| OxllmError::EnvVarMissing(var_name.clone()))?;

                expanded.push_str(&val);
                continue;
            }
        }
        expanded.push(ch);
    }

    Ok(expanded)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_expand_env_vars_success() {
        std::env::set_var("TEST_HOST", "127.0.0.1");
        std::env::set_var("TEST_KEY", "groq-key-123");

        let input = r#"
            host = "${TEST_HOST}"
            api_key = "${TEST_KEY}"
            other = "literal $10 string"
        "#;

        let result = expand_env_vars(input).unwrap();
        assert!(result.contains("host = \"127.0.0.1\""));
        assert!(result.contains("api_key = \"groq-key-123\""));
        assert!(result.contains("other = \"literal $10 string\""));
    }

    #[test]
    fn test_expand_env_vars_missing() {
        std::env::remove_var("MISSING_VAR_XYZ");
        let input = r#"api_key = "${MISSING_VAR_XYZ}""#;
        let result = expand_env_vars(input);
        assert!(
            matches!(result, Err(OxllmError::EnvVarMissing(ref name)) if name == "MISSING_VAR_XYZ")
        );
    }

    #[test]
    fn test_expand_env_vars_unclosed() {
        let input = r#"api_key = "${UNCLOSED"#;
        let result = expand_env_vars(input);
        assert!(matches!(result, Err(OxllmError::ConfigLoad(_))));
    }

    fn minimal_config() -> Config {
        toml::from_str(
            r#"
[server]
host = "127.0.0.1"
port = 8080
otel_endpoint = "http://127.0.0.1:4318"

[[providers]]
name = "p"
enabled = true
base_url = "http://127.0.0.1:9/v1/"
api_key = "k"
models = ["m"]

[virtual_models]
vm = [{ provider = "p", model = "m" }]
"#,
        )
        .unwrap()
    }

    #[test]
    fn test_validate_rejects_dangling_alias() {
        let mut config = minimal_config();
        config
            .aliases
            .insert("gpt-4o".to_string(), "no-such-vm".to_string());
        let err = config.validate().unwrap_err();
        assert!(err.to_string().contains("gpt-4o"), "got: {}", err);
        assert!(err.to_string().contains("no-such-vm"), "got: {}", err);
    }

    #[test]
    fn test_validate_rejects_unknown_default_model() {
        let mut config = minimal_config();
        config.server.default_model = Some("no-such-vm".to_string());
        let err = config.validate().unwrap_err();
        assert!(err.to_string().contains("default_model"), "got: {}", err);
    }

    #[test]
    fn test_validate_rejects_zero_circuit_threshold() {
        let mut config = minimal_config();
        config.server.circuit_failure_threshold = 0;
        let err = config.validate().unwrap_err();
        assert!(
            err.to_string().contains("circuit_failure_threshold"),
            "got: {}",
            err
        );
    }

    #[test]
    fn test_validate_accepts_alias_and_default_model() {
        let mut config = minimal_config();
        config
            .aliases
            .insert("gpt-4o".to_string(), "vm".to_string());
        config.server.default_model = Some("vm".to_string());
        config.validate().unwrap();
    }

    #[test]
    fn test_validate_rejects_zero_weight() {
        let mut config = minimal_config();
        config.virtual_models.get_mut("vm").unwrap()[0].weight = Some(0);
        let err = config.validate().unwrap_err();
        assert!(err.to_string().contains("weight"), "got: {}", err);
    }

    #[test]
    fn test_validate_accepts_positive_weight() {
        let mut config = minimal_config();
        config.virtual_models.get_mut("vm").unwrap()[0].weight = Some(3);
        config.validate().unwrap();
    }

    #[test]
    fn test_new_server_fields_default_to_current_behaviour() {
        let config = minimal_config();
        let server = config.server;
        assert_eq!(server.shutdown_timeout_secs, 30);
        assert_eq!(server.max_body_bytes, 64 * 1024 * 1024);
        assert!(server.watch_config);
        assert_eq!(server.circuit_failure_threshold, 3);
        assert_eq!(server.circuit_base_cooldown_secs, 60);
        assert_eq!(server.rate_limit_fallback_secs, 30);
        assert_eq!(server.default_model, None);
    }

    #[test]
    fn test_provider_api_defaults_to_openai() {
        let config = minimal_config();
        assert_eq!(config.providers[0].api, ApiFormat::Openai);
        config.validate().unwrap();
    }

    #[test]
    fn test_provider_api_anthropic_parses() {
        let config: Config = toml::from_str(
            r#"
[server]
host = "127.0.0.1"
port = 8080
otel_endpoint = "http://127.0.0.1:4318"

[[providers]]
name = "claude"
enabled = true
base_url = "http://127.0.0.1:9/v1/"
api_key = "k"
models = ["m"]
api = "anthropic"

[virtual_models]
vm = [{ provider = "claude", model = "m" }]
"#,
        )
        .unwrap();
        assert_eq!(config.providers[0].api, ApiFormat::Anthropic);
        assert_eq!(config.providers[0].api.as_str(), "anthropic");
        config.validate().unwrap();
    }

    #[test]
    fn test_provider_api_rejects_unknown_value() {
        let err = toml::from_str::<Config>(
            r#"
[server]
host = "127.0.0.1"
port = 8080
otel_endpoint = "http://127.0.0.1:4318"

[[providers]]
name = "p"
enabled = true
base_url = "http://127.0.0.1:9/v1/"
api_key = "k"
models = ["m"]
api = "gemini"

[virtual_models]
vm = [{ provider = "p", model = "m" }]
"#,
        )
        .unwrap_err();
        assert!(err.to_string().contains("gemini"), "got: {}", err);
    }

    #[test]
    fn test_provider_tuning_parses_and_defaults_to_none() {
        let config = minimal_config();
        let p = &config.providers[0];
        assert_eq!(p.circuit_failure_threshold, None);
        assert_eq!(p.circuit_base_cooldown_secs, None);
        assert_eq!(p.first_byte_timeout_secs, None);

        let tuned: Config = toml::from_str(
            r#"
[server]
host = "127.0.0.1"
port = 8080
otel_endpoint = "http://127.0.0.1:4318"

[[providers]]
name = "p"
enabled = true
base_url = "http://127.0.0.1:9/v1/"
api_key = "k"
models = ["m"]
circuit_failure_threshold = 1
circuit_base_cooldown_secs = 15
first_byte_timeout_secs = 20

[virtual_models]
vm = [{ provider = "p", model = "m" }]
"#,
        )
        .unwrap();
        let p = &tuned.providers[0];
        assert_eq!(p.circuit_failure_threshold, Some(1));
        assert_eq!(p.circuit_base_cooldown_secs, Some(15));
        assert_eq!(p.first_byte_timeout_secs, Some(20));
        tuned.validate().unwrap();
    }

    #[test]
    fn test_validate_rejects_zero_provider_tuning() {
        let mut config = minimal_config();
        config.providers[0].circuit_failure_threshold = Some(0);
        assert!(config
            .validate()
            .unwrap_err()
            .to_string()
            .contains("circuit_failure_threshold"));

        let mut config = minimal_config();
        config.providers[0].first_byte_timeout_secs = Some(0);
        assert!(config
            .validate()
            .unwrap_err()
            .to_string()
            .contains("first_byte_timeout_secs"));
    }

    #[test]
    fn test_validate_auth_header() {
        let mut config = minimal_config();
        assert_eq!(config.providers[0].auth_header, None);
        config.providers[0].auth_header = Some("X-Api-Key".into());
        config.validate().unwrap();

        config.providers[0].auth_header = Some("bad header".into());
        assert!(config
            .validate()
            .unwrap_err()
            .to_string()
            .contains("not a valid HTTP header name"));

        config.providers[0].auth_header = Some("X-Api-Key".into());
        config.providers[0].api = ApiFormat::Anthropic;
        assert!(config
            .validate()
            .unwrap_err()
            .to_string()
            .contains("only to api"));
    }

    /// Parses one provider from TOML lines appended to the required fields.
    fn provider_with(extra: &str) -> ProviderConfig {
        toml::from_str(&format!(
            "name = \"p\"\nenabled = true\nbase_url = \"http://x/v1/\"\napi_key = \"k\"\nmodels = [\"m\"]\n{extra}"
        ))
        .unwrap()
    }

    #[test]
    fn test_provider_headers_parse_inline_and_table_forms_and_default_empty() {
        let p = provider_with("");
        assert!(p.headers.is_empty());
        assert_eq!(p.forward_client_headers, None);
        let up = p.upstream_headers().unwrap();
        assert!(up.custom.is_empty() && up.forward.is_none());

        let inline = provider_with("headers = { \"HTTP-Referer\" = \"https://e.test\" }");
        assert_eq!(
            inline.upstream_headers().unwrap().custom["http-referer"],
            "https://e.test"
        );

        // The table form must be written after the plain keys.
        let table: ProviderConfig = toml::from_str(
            "name = \"p\"\nenabled = true\nbase_url = \"http://x/\"\napi_key = \"k\"\nmodels = [\"m\"]\n[headers]\nX-Title = \"oxllm\"\n",
        )
        .unwrap();
        assert_eq!(table.upstream_headers().unwrap().custom["x-title"], "oxllm");
    }

    #[test]
    fn test_provider_headers_validation() {
        let err = |extra: &str, api: &str| {
            provider_with(&format!("api = \"{api}\"\n{extra}"))
                .upstream_headers()
                .unwrap_err()
        };
        // A value with a newline is invalid, and the error never echoes it.
        let e = err("headers = { X-A = \"bad\\nvalue\" }", "openai");
        assert!(
            e.contains("not a valid HTTP header value") && !e.contains("bad"),
            "{e}"
        );
        assert!(err("headers = { \"bad name\" = \"v\" }", "openai")
            .contains("not a valid HTTP header name"));
        // Case-variant duplicates both pass a plain map and would both be sent.
        assert!(err(
            "headers = { Authorization-X = \"1\", authorization-x = \"2\" }",
            "openai"
        )
        .contains("differs only in case"));
        // The credential header is auth_header's job, per format.
        assert!(err("headers = { Authorization = \"v\" }", "openai").contains("credential header"));
        assert!(err(
            "headers = { api-key = \"v\" }\nauth_header = \"Api-Key\"",
            "openai"
        )
        .contains("credential header"));
        assert!(err("headers = { X-Api-Key = \"v\" }", "anthropic").contains("credential header"));
        // Framing headers are the HTTP client's.
        assert!(err("headers = { Host = \"v\" }", "openai").contains("set by oxllm itself"));
        assert!(
            err("headers = { Content-Length = \"1\" }", "openai").contains("set by oxllm itself")
        );
        // The key travels in one place whatever the format: Authorization,
        // x-api-key and the auth_header are all refused, so a second
        // credential can never ride alongside it.
        for api in ["openai", "anthropic"] {
            assert!(err("headers = { Authorization = \"v\" }", api).contains("credential header"));
            assert!(err("headers = { X-Api-Key = \"v\" }", api).contains("credential header"));
        }
        // Even with the key moved, Authorization stays refused.
        assert!(err(
            "auth_header = \"Api-Key\"\nheaders = { Authorization = \"v\" }",
            "openai"
        )
        .contains("credential header"));
        // Other authentication-looking headers are the operator's call.
        provider_with("headers = { X-Tenant-Token = \"v\" }")
            .upstream_headers()
            .unwrap();
    }

    #[test]
    fn test_forward_client_headers_validation() {
        let err = |list: &str| {
            provider_with(&format!("forward_client_headers = {list}"))
                .upstream_headers()
                .unwrap_err()
        };
        for denied in [
            "authorization",
            "x-api-key",
            "x-oxllm-model",
            "x-forwarded-for",
            "x-real-ip",
            "host",
        ] {
            assert!(
                err(&format!("[\"{denied}\"]")).contains("cannot be forwarded"),
                "{denied}"
            );
        }
        assert!(err("[\"bad name\"]").contains("not a valid HTTP header name"));
        let p =
            provider_with("auth_header = \"X-Gw-Key\"\nforward_client_headers = [\"x-gw-key\"]");
        assert!(p
            .upstream_headers()
            .unwrap_err()
            .contains("cannot be forwarded"));

        let ok = provider_with(
            "forward_client_headers = [\"X-Session-Id\", \"x-session-id\", \"user-agent\"]",
        )
        .upstream_headers()
        .unwrap();
        assert_eq!(ok.forward.unwrap().len(), 2, "duplicates collapse");
        assert_eq!(
            provider_with("forward_client_headers = []")
                .upstream_headers()
                .unwrap()
                .forward,
            Some(vec![])
        );
    }

    /// `validate()` runs the header checks on every load path, naming the
    /// provider.
    #[test]
    fn test_validate_rejects_bad_provider_headers() {
        let mut config = minimal_config();
        config.providers[0]
            .headers
            .insert("Authorization".into(), "x".into());
        let e = config.validate().unwrap_err().to_string();
        assert!(
            e.contains("Provider 'p'") && e.contains("credential header"),
            "{e}"
        );
    }

    // ---- nested virtual models ------------------------------------------

    /// Builds a config with providers `p1..p4` and the given virtual models,
    /// written as TOML array bodies (`{ virtual = "b" }`, `{ provider = ... }`).
    fn nested_config(vms: &[(&str, &str)]) -> Config {
        let mut toml = String::from(
            r#"
[server]
host = "127.0.0.1"
port = 8080
otel_endpoint = "http://127.0.0.1:4318"
"#,
        );
        for p in ["p1", "p2", "p3", "p4"] {
            toml.push_str(&format!(
                "\n[[providers]]\nname = \"{p}\"\nenabled = true\nbase_url = \"http://127.0.0.1:9/v1/\"\napi_key = \"k\"\nmodels = [\"m\"]\n"
            ));
        }
        toml.push_str("\n[virtual_models]\n");
        for (name, body) in vms {
            toml.push_str(&format!("{name} = [{body}]\n"));
        }
        toml::from_str(&toml).unwrap()
    }

    fn leaf(p: &str) -> String {
        format!("{{ provider = \"{p}\", model = \"m\" }}")
    }
    fn refer(v: &str) -> String {
        format!("{{ virtual = \"{v}\" }}")
    }
    fn flat_names(config: &Config, vm: &str) -> Vec<String> {
        config.flatten_virtual_models().unwrap()[vm]
            .iter()
            .map(|t| t.provider.clone())
            .collect()
    }

    #[test]
    fn test_nested_rejects_self_reference() {
        let c = nested_config(&[("a", &refer("a"))]);
        let err = c.validate().unwrap_err().to_string();
        assert!(err.contains("a -> a"), "got: {err}");
    }

    #[test]
    fn test_nested_rejects_two_cycle_naming_the_path() {
        let c = nested_config(&[("a", &refer("b")), ("b", &refer("a"))]);
        let err = c.validate().unwrap_err().to_string();
        assert!(err.contains("a -> b -> a"), "got: {err}");
    }

    #[test]
    fn test_nested_rejects_long_cycle_naming_the_full_path() {
        let c = nested_config(&[("a", &refer("b")), ("b", &refer("c")), ("c", &refer("a"))]);
        let err = c.validate().unwrap_err().to_string();
        assert!(err.contains("a -> b -> c -> a"), "got: {err}");
    }

    #[test]
    fn test_nested_cycle_path_excludes_the_entry_chain() {
        // root -> a -> b -> a: the cycle is a -> b -> a, not root -> ...
        let c = nested_config(&[
            ("root", &refer("a")),
            ("a", &refer("b")),
            ("b", &format!("{}, {}", leaf("p1"), refer("a"))),
        ]);
        let err = c.validate().unwrap_err().to_string();
        assert!(err.contains("a -> b -> a"), "got: {err}");
        assert!(!err.contains("root"), "got: {err}");
    }

    #[test]
    fn test_nested_accepts_diamond() {
        let c = nested_config(&[
            ("a", &format!("{}, {}", refer("b"), refer("c"))),
            ("b", &refer("d")),
            ("c", &refer("d")),
            ("d", &leaf("p1")),
        ]);
        c.validate().unwrap();
        // The shared leaf appears once.
        assert_eq!(flat_names(&c, "a"), ["p1"]);
    }

    #[test]
    fn test_nested_rejects_undefined_reference() {
        let c = nested_config(&[("a", &refer("ghost"))]);
        let err = c.validate().unwrap_err().to_string();
        assert!(
            err.contains("undefined virtual model 'ghost'"),
            "got: {err}"
        );
    }

    #[test]
    fn test_nested_rejects_excess_depth_without_overflow() {
        // A chain longer than the limit: must error, not recurse unboundedly.
        let n = MAX_VIRTUAL_MODEL_DEPTH + 5;
        let mut vms: Vec<(String, String)> = (0..n)
            .map(|i| (format!("v{i}"), refer(&format!("v{}", i + 1))))
            .collect();
        vms.push((format!("v{n}"), leaf("p1")));
        let refs: Vec<(&str, &str)> = vms.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
        let err = nested_config(&refs).validate().unwrap_err().to_string();
        assert!(err.contains("nest deeper than"), "got: {err}");
        // And a chain exactly at the limit is accepted.
        let n = MAX_VIRTUAL_MODEL_DEPTH - 1;
        let mut vms: Vec<(String, String)> = (0..n)
            .map(|i| (format!("v{i}"), refer(&format!("v{}", i + 1))))
            .collect();
        vms.push((format!("v{n}"), leaf("p1")));
        let refs: Vec<(&str, &str)> = vms.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
        nested_config(&refs).validate().unwrap();
    }

    #[test]
    fn test_flatten_is_cycle_safe_without_validate() {
        let c = nested_config(&[("a", &refer("b")), ("b", &refer("a"))]);
        // Never called validate(): flattening must refuse, not loop.
        assert!(c.flatten_virtual_models().is_err());
    }

    #[test]
    fn test_flatten_preserves_group_order_and_dedups() {
        // general -> [gemma, granite]; each group has two runtimes; p2 is
        // shared by both groups and a direct leaf follows.
        let c = nested_config(&[
            (
                "general",
                &format!("{}, {}, {}", refer("gemma"), refer("granite"), leaf("p4")),
            ),
            ("gemma", &format!("{}, {}", leaf("p1"), leaf("p2"))),
            ("granite", &format!("{}, {}", leaf("p3"), leaf("p2"))),
        ]);
        c.validate().unwrap();
        assert_eq!(flat_names(&c, "general"), ["p1", "p2", "p3", "p4"]);
        // Referenced models stay usable on their own.
        assert_eq!(flat_names(&c, "gemma"), ["p1", "p2"]);
    }

    #[test]
    fn test_flatten_applies_reference_priority_to_whole_group() {
        let c = nested_config(&[
            (
                "x",
                &format!(
                    "{}, {}",
                    "{ virtual = \"late\", priority = 2 }", "{ virtual = \"early\", priority = 1 }"
                ),
            ),
            ("late", &format!("{}, {}", leaf("p1"), leaf("p2"))),
            ("early", &format!("{}, {}", leaf("p3"), leaf("p4"))),
        ]);
        c.validate().unwrap();
        assert_eq!(flat_names(&c, "x"), ["p3", "p4", "p1", "p2"]);
    }

    #[test]
    fn test_nested_rejects_weight_on_reference_and_mixed_target() {
        let c = nested_config(&[("a", "{ virtual = \"b\", weight = 2 }"), ("b", &leaf("p1"))]);
        assert!(c.validate().unwrap_err().to_string().contains("weight"));
        let c = nested_config(&[
            ("a", "{ virtual = \"b\", provider = \"p1\", model = \"m\" }"),
            ("b", &leaf("p1")),
        ]);
        assert!(c
            .validate()
            .unwrap_err()
            .to_string()
            .contains("use one or the other"));
        let c = nested_config(&[("a", "{ priority = 1 }")]);
        assert!(c.validate().is_err());
    }

    #[test]
    fn test_flat_configs_flatten_to_themselves() {
        let c = nested_config(&[("a", &format!("{}, {}", leaf("p2"), leaf("p1")))]);
        assert_eq!(flat_names(&c, "a"), ["p2", "p1"]);
    }

    fn decision_config() -> Config {
        let mut config = minimal_config();
        config.virtual_models.insert(
            "judge".to_string(),
            vec![VirtualModelTarget {
                provider: "p".to_string(),
                model: "m".to_string(),
                priority: None,
                weight: None,
                virtual_ref: None,
            }],
        );
        config.virtual_models.insert("auto".to_string(), Vec::new());
        config
            .policies
            .insert("auto".to_string(), PolicyConfig::Decision);
        let mut criteria = serde_json::Map::new();
        for (k, v) in [
            ("easy", "Factual Q&A"),
            ("standard", "Ordinary work"),
            ("complex", "Design decisions"),
        ] {
            criteria.insert(k.to_string(), serde_json::Value::String(v.to_string()));
        }
        config.decision.insert(
            "auto".to_string(),
            DecisionConfig {
                judge: "judge".to_string(),
                fallback: "standard".to_string(),
                outcomes: HashMap::from([
                    ("easy".to_string(), "vm".to_string()),
                    ("standard".to_string(), "vm".to_string()),
                    ("complex".to_string(), "vm".to_string()),
                ]),
                question: DecisionQuestion {
                    instructions: "Classify.".to_string(),
                    criteria,
                },
                timeout_ms: 1500,
                max_chars: 8000,
                context_tags: default_decision_context_tags(),
                tie_break: Vec::new(),
                hysteresis_margin: 0.2,
                temperature: None,
                min_probability: HashMap::new(),
            },
        );
        config
    }

    #[test]
    fn test_decision_config_validates() {
        decision_config().validate().unwrap();
    }

    #[test]
    fn test_decision_criteria_order_survives_toml_parse() {
        // Non-alphabetical criteria order must survive the TOML parse: the
        // order is load-bearing for the judge's decision.
        let toml_str = r#"
[server]
host = "127.0.0.1"
port = 8080
otel_endpoint = "http://127.0.0.1:4318"

[[providers]]
name = "p"
enabled = true
base_url = "http://127.0.0.1:9/v1/"
api_key = "k"
models = ["m"]

[virtual_models]
vm = [{ provider = "p", model = "m" }]
judge = [{ provider = "p", model = "m" }]
auto = []

[policies]
auto = "decision"

[decision.auto]
judge = "judge"
fallback = "standard"

[decision.auto.outcomes]
standard = "vm"
easy = "vm"
complex = "vm"

[decision.auto.question]
instructions = "Classify."

[decision.auto.question.criteria]
standard = "Ordinary work"
complex = "Design decisions"
easy = "Factual Q&A"
"#;
        let config: Config = toml::from_str(toml_str).unwrap();
        config.validate().unwrap();
        let runtime = crate::state::DecisionRuntime::from_config("auto", &config.decision["auto"]);
        let body = crate::decision::judge_body(&runtime, "prompt");
        let serialized = serde_json::to_string(&body).unwrap();
        let criteria = &serialized[serialized.find("\"criteria\"").unwrap()..];
        let standard = criteria.find("\"standard\"").unwrap();
        let complex = criteria.find("\"complex\"").unwrap();
        let easy = criteria.find("\"easy\"").unwrap();
        assert!(
            standard < complex && complex < easy,
            "criteria order must be standard, complex, easy (neither sorted nor \
             reverse-sorted); got: {serialized}"
        );
    }

    #[test]
    fn test_decision_question_rejects_unknown_fields() {
        // `instructions` is intact and an extra key is present: only
        // deny_unknown_fields can reject this.
        let result: std::result::Result<DecisionQuestion, _> = toml::from_str(
            r#"
instructions = "Classify."
extraneous = "typo"
[criteria]
easy = "a"
"#,
        );
        assert!(result.is_err(), "an unknown field must fail loud");
    }

    #[test]
    fn test_decision_config_rejects_unknown_fields() {
        // The reserved `[decision.<n>.hysteresis]` table is rejected until
        // size-scaled hysteresis is implemented.
        let result: std::result::Result<DecisionConfig, _> = toml::from_str(
            r#"
judge = "judge"
fallback = "easy"
[outcomes]
easy = "vm"
[question]
instructions = "Classify."
[question.criteria]
easy = "a"
[hysteresis]
margin = 0.3
"#,
        );
        assert!(
            result.is_err(),
            "the reserved hysteresis table must be rejected"
        );
    }

    #[test]
    fn test_decision_validation_rejects_missing_table() {
        let mut config = decision_config();
        config.decision.remove("auto");
        let err = config.validate().unwrap_err();
        assert!(err.to_string().contains("[decision.auto]"), "got: {}", err);
    }

    #[test]
    fn test_decision_validation_rejects_table_without_policy() {
        let mut config = decision_config();
        config.policies.remove("auto");
        let err = config.validate().unwrap_err();
        assert!(err.to_string().contains("\"decision\""), "got: {}", err);
    }

    #[test]
    fn test_decision_validation_rejects_missing_empty_vm_entry() {
        let mut config = decision_config();
        config.virtual_models.remove("auto");
        let err = config.validate().unwrap_err();
        assert!(err.to_string().contains("auto = []"), "got: {}", err);
    }

    #[test]
    fn test_decision_validation_rejects_targets_on_decision_vm() {
        let mut config = decision_config();
        config.virtual_models.insert(
            "auto".to_string(),
            vec![VirtualModelTarget {
                provider: "p".to_string(),
                model: "m".to_string(),
                priority: None,
                weight: None,
                virtual_ref: None,
            }],
        );
        let err = config.validate().unwrap_err();
        assert!(err.to_string().contains("never be used"), "got: {}", err);
    }

    #[test]
    fn test_decision_validation_rejects_self_reference() {
        let mut config = decision_config();
        let cfg = config.decision.get_mut("auto").unwrap();
        cfg.outcomes.insert("easy".to_string(), "auto".to_string());
        let err = config.validate().unwrap_err();
        assert!(err.to_string().contains("cycle"), "got: {}", err);
        assert!(err.to_string().contains("auto -> auto"), "got: {}", err);
    }

    #[test]
    fn test_decision_validation_rejects_three_node_cycle() {
        let mut config = decision_config();
        // auto -> mid (a second decision model) -> auto
        config.virtual_models.insert("mid".to_string(), Vec::new());
        config
            .policies
            .insert("mid".to_string(), PolicyConfig::Decision);
        let mut criteria = serde_json::Map::new();
        criteria.insert(
            "go".to_string(),
            serde_json::Value::String("back".to_string()),
        );
        criteria.insert(
            "safe".to_string(),
            serde_json::Value::String("stay put".to_string()),
        );
        config.decision.insert(
            "mid".to_string(),
            DecisionConfig {
                judge: "judge".to_string(),
                fallback: "safe".to_string(),
                outcomes: HashMap::from([
                    ("go".to_string(), "auto".to_string()),
                    ("safe".to_string(), "vm".to_string()),
                ]),
                question: DecisionQuestion {
                    instructions: "Classify.".to_string(),
                    criteria,
                },
                timeout_ms: 1500,
                max_chars: 8000,
                context_tags: default_decision_context_tags(),
                tie_break: Vec::new(),
                hysteresis_margin: 0.2,
                temperature: None,
                min_probability: HashMap::new(),
            },
        );
        let cfg = config.decision.get_mut("auto").unwrap();
        cfg.outcomes.insert("easy".to_string(), "mid".to_string());
        let err = config.validate().unwrap_err();
        assert!(err.to_string().contains("cycle"), "got: {}", err);
    }

    #[test]
    fn test_decision_validation_caps_depth_at_three() {
        // A chain of 4 decision models rejects; 3 passes.
        let mut config = decision_config();
        for name in ["d1", "d2", "d3"] {
            config.virtual_models.insert(name.to_string(), Vec::new());
            config
                .policies
                .insert(name.to_string(), PolicyConfig::Decision);
            let mut criteria = serde_json::Map::new();
            criteria.insert(
                "go".to_string(),
                serde_json::Value::String("next".to_string()),
            );
            criteria.insert(
                "safe".to_string(),
                serde_json::Value::String("stay put".to_string()),
            );
            config.decision.insert(
                name.to_string(),
                DecisionConfig {
                    judge: "judge".to_string(),
                    fallback: "safe".to_string(),
                    outcomes: HashMap::from([
                        ("go".to_string(), "vm".to_string()),
                        ("safe".to_string(), "vm".to_string()),
                    ]),
                    question: DecisionQuestion {
                        instructions: "Classify.".to_string(),
                        criteria,
                    },
                    timeout_ms: 1500,
                    max_chars: 8000,
                    context_tags: default_decision_context_tags(),
                    tie_break: Vec::new(),
                    hysteresis_margin: 0.2,
                    temperature: None,
                    min_probability: HashMap::new(),
                },
            );
        }
        // auto -> d1 -> d2 -> d3: four decision nodes, one too many.
        let cfg = config.decision.get_mut("auto").unwrap();
        cfg.outcomes.insert("easy".to_string(), "d1".to_string());
        config
            .decision
            .get_mut("d1")
            .unwrap()
            .outcomes
            .insert("go".to_string(), "d2".to_string());
        config
            .decision
            .get_mut("d2")
            .unwrap()
            .outcomes
            .insert("go".to_string(), "d3".to_string());
        let err = config.validate().unwrap_err();
        assert!(err.to_string().contains("deeper than 3"), "got: {}", err);

        // Exactly three decision nodes passes.
        config
            .decision
            .get_mut("d2")
            .unwrap()
            .outcomes
            .insert("go".to_string(), "vm".to_string());
        config.validate().unwrap();
    }

    #[test]
    fn test_decision_validation_rejects_decision_fallback() {
        let mut config = decision_config();
        config.virtual_models.insert("mid".to_string(), Vec::new());
        config
            .policies
            .insert("mid".to_string(), PolicyConfig::Decision);
        let mut criteria = serde_json::Map::new();
        criteria.insert(
            "go".to_string(),
            serde_json::Value::String("next".to_string()),
        );
        config.decision.insert(
            "mid".to_string(),
            DecisionConfig {
                judge: "judge".to_string(),
                fallback: "go".to_string(),
                outcomes: HashMap::from([("go".to_string(), "vm".to_string())]),
                question: DecisionQuestion {
                    instructions: "Classify.".to_string(),
                    criteria,
                },
                timeout_ms: 1500,
                max_chars: 8000,
                context_tags: default_decision_context_tags(),
                tie_break: Vec::new(),
                hysteresis_margin: 0.2,
                temperature: None,
                min_probability: HashMap::new(),
            },
        );
        let cfg = config.decision.get_mut("auto").unwrap();
        cfg.outcomes.insert("easy".to_string(), "vm".to_string());
        cfg.fallback = "easy".to_string();
        cfg.outcomes.insert("easy".to_string(), "mid".to_string());
        let err = config.validate().unwrap_err();
        assert!(err.to_string().contains("terminate"), "got: {}", err);
    }

    #[test]
    fn test_decision_validation_rejects_criteria_outcome_mismatch() {
        let mut config = decision_config();
        let cfg = config.decision.get_mut("auto").unwrap();
        cfg.outcomes.remove("complex");
        let err = config.validate().unwrap_err();
        assert!(
            err.to_string().contains("must match exactly"),
            "got: {}",
            err
        );
    }

    #[test]
    fn test_decision_validation_rejects_unknown_fallback() {
        let mut config = decision_config();
        config.decision.get_mut("auto").unwrap().fallback = "nope".to_string();
        let err = config.validate().unwrap_err();
        assert!(
            err.to_string().contains("not one of the outcomes"),
            "got: {}",
            err
        );
    }

    #[test]
    fn test_decision_validation_rejects_decision_judge() {
        let mut config = decision_config();
        config.decision.get_mut("auto").unwrap().judge = "auto".to_string();
        let err = config.validate().unwrap_err();
        assert!(err.to_string().contains("judge"), "got: {}", err);
    }

    #[test]
    fn test_decision_validation_rejects_judge_without_openai_provider() {
        let mut config = minimal_config();
        // An Anthropic-only judge pool cannot serve the systemone call.
        config
            .providers
            .push(crate::config::ProviderConfig {
                name: "anth".to_string(),
                enabled: true,
                base_url: "http://127.0.0.1:9/v1/".to_string(),
                api_key: "k".to_string(),
                models: vec!["m".to_string()],
                api: ApiFormat::Anthropic,
                ..toml::from_str::<ProviderConfig>(
                    "name = \"x\"\nenabled = true\nbase_url = \"http://x/\"\napi_key = \"k\"\nmodels = [\"m\"]",
                )
                .unwrap()
            });
        config
            .virtual_models
            .insert("judge".to_string(), Vec::new());
        // ... build a full decision config with the anthropic judge
        let mut criteria = serde_json::Map::new();
        criteria.insert(
            "easy".to_string(),
            serde_json::Value::String("a".to_string()),
        );
        config.virtual_models.insert("auto".to_string(), Vec::new());
        config
            .policies
            .insert("auto".to_string(), PolicyConfig::Decision);
        config.decision.insert(
            "auto".to_string(),
            DecisionConfig {
                judge: "judge".to_string(),
                fallback: "easy".to_string(),
                outcomes: HashMap::from([("easy".to_string(), "vm".to_string())]),
                question: DecisionQuestion {
                    instructions: "Classify.".to_string(),
                    criteria,
                },
                timeout_ms: 1500,
                max_chars: 8000,
                context_tags: default_decision_context_tags(),
                tie_break: Vec::new(),
                hysteresis_margin: 0.2,
                temperature: None,
                min_probability: HashMap::new(),
            },
        );
        // Judge pool entry that flattens to the anthropian provider.
        config
            .virtual_models
            .get_mut("judge")
            .unwrap()
            .push(VirtualModelTarget {
                provider: "anth".to_string(),
                model: "m".to_string(),
                priority: None,
                weight: None,
                virtual_ref: None,
            });
        let err = config.validate().unwrap_err();
        assert!(err.to_string().contains("openai"), "got: {}", err);
    }

    #[test]
    fn test_decision_validation_rejects_virtual_ref_to_decision() {
        let mut config = decision_config();
        config.virtual_models.insert(
            "group".to_string(),
            vec![VirtualModelTarget {
                provider: String::new(),
                model: String::new(),
                priority: None,
                weight: None,
                virtual_ref: Some("auto".to_string()),
            }],
        );
        let err = config.validate().unwrap_err();
        assert!(
            err.to_string().contains("no static targets"),
            "got: {}",
            err
        );
    }

    #[test]
    fn test_decision_validation_rejects_bad_numbers_and_tags() {
        let mut config = decision_config();
        config.decision.get_mut("auto").unwrap().timeout_ms = 0;
        assert!(config.validate().is_err());
        let mut config = decision_config();
        config.decision.get_mut("auto").unwrap().hysteresis_margin = 1.5;
        assert!(config.validate().is_err());
        let mut config = decision_config();
        config
            .decision
            .get_mut("auto")
            .unwrap()
            .min_probability
            .insert("complex".to_string(), 1.5);
        assert!(config.validate().is_err());
        let mut config = decision_config();
        config
            .decision
            .get_mut("auto")
            .unwrap()
            .min_probability
            .insert("nope".to_string(), 0.5);
        assert!(config.validate().is_err());
        let mut config = decision_config();
        config
            .decision
            .get_mut("auto")
            .unwrap()
            .context_tags
            .push("bad tag".to_string());
        assert!(config.validate().is_err());
        let mut config = decision_config();
        config
            .decision
            .get_mut("auto")
            .unwrap()
            .tie_break
            .push("nope".to_string());
        assert!(config.validate().is_err());
        let mut config = decision_config();
        config
            .decision
            .get_mut("auto")
            .unwrap()
            .tie_break
            .push("easy".to_string());
        config
            .decision
            .get_mut("auto")
            .unwrap()
            .tie_break
            .push("easy".to_string());
        assert!(config.validate().is_err());
    }

    #[test]
    fn test_decision_coverage_warnings_name_missing_formats() {
        // Mixed-format pools: the pure warning list names the decision,
        // the outcome and the missing format, and stays a warning (the
        // config validates).
        let mut config = minimal_config();
        config.providers.push(ProviderConfig {
            name: "anth".to_string(),
            enabled: true,
            base_url: "http://127.0.0.1:9/v1/".to_string(),
            api_key: "k".to_string(),
            models: vec!["am".to_string()],
            api: ApiFormat::Anthropic,
            ..minimal_config().providers[0].clone()
        });
        config.virtual_models.insert(
            "judge".to_string(),
            vec![VirtualModelTarget {
                provider: "p".to_string(),
                model: "m".to_string(),
                priority: None,
                weight: None,
                virtual_ref: None,
            }],
        );
        config.virtual_models.insert(
            "vm-easy".to_string(),
            vec![VirtualModelTarget {
                provider: "p".to_string(),
                model: "m".to_string(),
                priority: None,
                weight: None,
                virtual_ref: None,
            }],
        );
        config.virtual_models.insert(
            "vm-complex".to_string(),
            vec![VirtualModelTarget {
                provider: "anth".to_string(),
                model: "am".to_string(),
                priority: None,
                weight: None,
                virtual_ref: None,
            }],
        );
        config.virtual_models.insert(
            "vm-standard".to_string(),
            vec![
                VirtualModelTarget {
                    provider: "p".to_string(),
                    model: "m".to_string(),
                    priority: None,
                    weight: None,
                    virtual_ref: None,
                },
                VirtualModelTarget {
                    provider: "anth".to_string(),
                    model: "am".to_string(),
                    priority: None,
                    weight: None,
                    virtual_ref: None,
                },
            ],
        );
        config.virtual_models.insert("auto".to_string(), Vec::new());
        config
            .policies
            .insert("auto".to_string(), PolicyConfig::Decision);
        let mut criteria = serde_json::Map::new();
        for k in ["easy", "standard", "complex"] {
            criteria.insert(k.to_string(), serde_json::Value::String("d".to_string()));
        }
        config.decision.insert(
            "auto".to_string(),
            DecisionConfig {
                judge: "judge".to_string(),
                fallback: "standard".to_string(),
                outcomes: HashMap::from([
                    ("easy".to_string(), "vm-easy".to_string()),
                    ("standard".to_string(), "vm-standard".to_string()),
                    ("complex".to_string(), "vm-complex".to_string()),
                ]),
                question: DecisionQuestion {
                    instructions: "Classify.".to_string(),
                    criteria,
                },
                timeout_ms: 1500,
                max_chars: 8000,
                context_tags: default_decision_context_tags(),
                tie_break: Vec::new(),
                hysteresis_margin: 0.2,
                temperature: None,
                min_probability: HashMap::new(),
            },
        );
        // Still a valid config: single-format routers are legitimate.
        config.validate().unwrap();
        let warnings = config.decision_coverage_warnings();
        let joined = warnings.join("\n");
        assert!(
            joined.contains("outcome 'complex'") && joined.contains("api = \"openai\""),
            "warnings: {joined}"
        );
        assert!(
            joined.contains("outcome 'easy'") && joined.contains("api = \"anthropic\""),
            "warnings: {joined}"
        );
        assert!(
            !joined.contains("outcome 'standard'"),
            "the both-format fallback must not warn: {joined}"
        );
        assert!(
            !joined.contains("judge"),
            "the judge pool check is separate: {joined}"
        );
    }

    #[test]
    fn test_decision_temperature_range() {
        // 0 and 2 are accepted (inclusive); outside rejects.
        let mut config = decision_config();
        config.decision.get_mut("auto").unwrap().temperature = Some(0.0);
        config.validate().unwrap();
        config.decision.get_mut("auto").unwrap().temperature = Some(2.0);
        config.validate().unwrap();
        config.decision.get_mut("auto").unwrap().temperature = Some(-0.1);
        let err = config.validate().unwrap_err();
        assert!(err.to_string().contains("temperature"), "got: {}", err);
        config.decision.get_mut("auto").unwrap().temperature = Some(2.1);
        let err = config.validate().unwrap_err();
        assert!(err.to_string().contains("temperature"), "got: {}", err);
        // Absent is the default and validates.
        config.decision.get_mut("auto").unwrap().temperature = None;
        config.validate().unwrap();
    }

    #[test]
    fn test_decision_temperature_parses_from_toml() {
        let toml_str = r#"
[server]
host = "127.0.0.1"
port = 8080
otel_endpoint = "http://127.0.0.1:4318"

[[providers]]
name = "p"
enabled = true
base_url = "http://127.0.0.1:9/v1/"
api_key = "k"
models = ["m"]

[virtual_models]
vm = [{ provider = "p", model = "m" }]
judge = [{ provider = "p", model = "m" }]
auto = []

[policies]
auto = "decision"

[decision.auto]
judge = "judge"
fallback = "standard"
temperature = 1.25

[decision.auto.outcomes]
standard = "vm"

[decision.auto.question]
instructions = "Classify."

[decision.auto.question.criteria]
standard = "Ordinary work"
"#;
        let config: Config = toml::from_str(toml_str).unwrap();
        config.validate().unwrap();
        assert_eq!(config.decision["auto"].temperature, Some(1.25));
        // Omitted: no field, no change in behaviour.
        let config: Config =
            toml::from_str(toml_str.replace("\ntemperature = 1.25\n", "\n").as_str()).unwrap();
        config.validate().unwrap();
        assert_eq!(config.decision["auto"].temperature, None);
    }

    #[test]
    fn test_decision_coverage_warnings_recurse_into_nested_decision() {
        // auto -> complex = the `docs` decision model; docs' outcomes are
        // OpenAI-only. The warning must name the inner router and report
        // its real leaves, not skip the nested outcome and not claim a
        // both-formats gap on the decision model itself.
        let mut config = decision_config();
        let mk_cfg = |fallback: &str, outcomes: &[(&str, &str)]| {
            let mut criteria = serde_json::Map::new();
            for (k, _) in outcomes {
                criteria.insert(k.to_string(), serde_json::Value::String("d".to_string()));
            }
            DecisionConfig {
                judge: "judge".to_string(),
                fallback: fallback.to_string(),
                outcomes: outcomes
                    .iter()
                    .map(|(k, v)| (k.to_string(), v.to_string()))
                    .collect(),
                question: DecisionQuestion {
                    instructions: "Classify.".to_string(),
                    criteria,
                },
                timeout_ms: 1500,
                max_chars: 8000,
                context_tags: default_decision_context_tags(),
                tie_break: Vec::new(),
                hysteresis_margin: 0.2,
                temperature: None,
                min_probability: HashMap::new(),
            }
        };
        config.virtual_models.insert("docs".to_string(), Vec::new());
        config
            .policies
            .insert("docs".to_string(), PolicyConfig::Decision);
        config.decision.insert(
            "docs".to_string(),
            mk_cfg("code", &[("prose", "vm"), ("code", "vm")]),
        );
        let auto = config.decision.get_mut("auto").unwrap();
        auto.outcomes
            .insert("complex".to_string(), "docs".to_string());
        config.validate().unwrap();

        let warnings = config.decision_coverage_warnings().join("\n");
        assert!(
            warnings.contains("outcome 'complex -> inner docs (prose)'")
                && warnings.contains("api = \"anthropic\""),
            "the nested leaf must name the inner router: {warnings}"
        );
        assert!(
            !warnings.contains("outcome 'complex' "),
            "the decision model itself is not a leaf: {warnings}"
        );
        assert!(
            warnings.contains("the inner router's fallback outcome"),
            "a nested gap must say whose fallback it degrades to: {warnings}"
        );

        // The recursion is guarded: a cyclic chain (which validation
        // rejects) must still terminate when the pure function is called
        // on an unvalidated config.
        let mut cyclic = config.clone();
        cyclic
            .decision
            .get_mut("docs")
            .unwrap()
            .outcomes
            .insert("prose".to_string(), "auto".to_string());
        let _ = cyclic.decision_coverage_warnings();
    }

    #[test]
    fn test_decision_validation_checks_each_table_independently() {
        // A valid first table must not mask a broken second one: every
        // [decision.<name>] table is validated on its own.
        let mut config = decision_config();
        config.virtual_models.insert("docs".to_string(), Vec::new());
        config
            .policies
            .insert("docs".to_string(), PolicyConfig::Decision);
        let mut criteria = serde_json::Map::new();
        criteria.insert(
            "prose".to_string(),
            serde_json::Value::String("writing".to_string()),
        );
        // Broken: fallback "code" is not one of the outcomes.
        config.decision.insert(
            "docs".to_string(),
            DecisionConfig {
                judge: "judge".to_string(),
                fallback: "code".to_string(),
                outcomes: HashMap::from([("prose".to_string(), "vm".to_string())]),
                question: DecisionQuestion {
                    instructions: "Prose or code?".to_string(),
                    criteria,
                },
                timeout_ms: 1500,
                max_chars: 8000,
                context_tags: default_decision_context_tags(),
                tie_break: Vec::new(),
                hysteresis_margin: 0.2,
                temperature: None,
                min_probability: HashMap::new(),
            },
        );
        let err = config.validate().unwrap_err();
        assert!(
            err.to_string().contains("docs"),
            "the second table's error must name it; got: {}",
            err
        );
        // Fixing the second table makes the whole config valid.
        let docs = config.decision.get_mut("docs").unwrap();
        docs.fallback = "prose".to_string();
        config.validate().unwrap();
    }

    #[test]
    fn test_decision_validation_accepts_default_model_alias_to_decision() {
        let mut config = decision_config();
        config.server.default_model = Some("auto".to_string());
        config.validate().unwrap();
        config
            .aliases
            .insert("gpt-auto".to_string(), "auto".to_string());
        config.validate().unwrap();
    }
}
