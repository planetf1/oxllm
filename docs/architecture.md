# Technical Architecture & Design Document: `oxllm`

`oxllm` (Oxide LLM Proxy) is a minimalist, ultra-low-footprint adaptive routing gateway written in Rust. It exposes a single OpenAI-compatible interface, proxying requests to a tiered fallback pool of free-tier LLM providers. It operates entirely in memory with zero local disk persistence, making it highly optimized for edge devices, routers, and developer workstations.

---

## 1. System Philosophy & Target Constraints

* **Zero-Disk Dependency:** No SQLite or local caching. State is maintained strictly in memory using thread-safe primitives.
* **Resource Ceilings:**
    * **Binary Size:** < 15 MB (stripped, release build targeting musl/macOS).
    * **Memory Footprint:** < 25 MB RAM at idle; < 40 MB under concurrent load.
    * **Latency Overhead:** < 2 ms internal routing overhead (excluding upstream network request).
* **Platforms:** Native execution on macOS (Apple Silicon/Intel) and Linux (including openwrt/musl edge router targets).
* **Execution Modes:** Interactive foreground CLI tool or persistent background service (`systemd` / `launchd`).

---

## 2. Architecture & Request Pipeline

```
[Agent Framework] 
       │
       ▼ (OpenAI Spec: :8080/v1/*)
┌────────────────────────────────────────────────────────┐
│ oxllm Core Engine                                      │
│                                                        │
│  ┌──────────────────┐      ┌────────────────────────┐  │
│  │   Axum Router    │ ────>│  In-Memory State Pool  │  │
│  └─────────┬────────┘      │  (Providers & Limits)  │  │
│            │               └────────────────────────┘  │
│            ▼                                           │
│  ┌──────────────────┐      ┌────────────────────────┐  │
│  │ Adaptive Failure │<──── │ OTel Exporter Backend  │  │
│  │    Loop (SSE)    │      └───────────┬────────────┘  │
│  └─────────┬────────┘                  │               │
└────────────┼───────────────────────────┼───────────────┘
             │                           │ (JSON over HTTP/4318)
             ▼                           ▼
   [Upstream Providers]          [otelite Collector]
(Groq, SambaNova, Cerebras...)
```

### Supported Endpoints
1.  `POST /v1/chat/completions` – Supports both standard JSON payloads and Server-Sent Events (SSE) streaming (`stream: true`).
2.  `POST /v1/completions` – Raw (non-chat) completions for fill-in-the-middle clients such as editor autocomplete. Also supports SSE streaming; no buffering beyond the per-chunk forward.
3.  `POST /v1/embeddings` – Standard non-streaming batch vectors.
4.  `GET /v1/models` – Returns a consolidated virtual array of all models exposed by currently active and healthy upstream providers.
5.  `GET /status` – Administrative endpoint displaying per-provider circuit state, per-(provider, model) request counters and token volumes, per-route latency distributions (p50/p95/p99 total and TTFT), and last request time. Localhost-restricted.
6. `POST /reload` – Administrative endpoint triggering config hot-reload via HTTP. Same effect as SIGHUP. Localhost-restricted.
7. `GET /health` – Lightweight health-check endpoint. Localhost-restricted.
8. `POST /admin/providers/{name}/offline` – Manually mark a provider as disabled. Localhost-restricted.
9. `POST /admin/providers/{name}/online` – Re-enable a manually disabled provider. Localhost-restricted.
10. `POST /admin/providers/{name}/reset` – Reset a provider's circuit-breaker state and failure counters. Localhost-restricted.
11. `POST /v1/messages` and `POST /v1/messages/count_tokens` – Anthropic Messages API passthrough (SSE streaming for `/v1/messages`). See below.
12. `/v1/responses` (create, `compact`, `input_tokens`, `{id}`, `{id}/input_items`, `{id}/cancel`) and `/v1/conversations` (create, `{id}`, `{id}/items`, `{id}/items/{item_id}`) – OpenAI Responses and Conversations API passthrough with provider-pinned state. See §6.

**Upstream URLs.** Every upstream URL is built by `join_upstream` in `routes.rs`: the route path is joined onto the provider's `base_url` and the query string configured on `base_url` is kept (`Url::join` alone discards it), with a forwarded call's own query appended. That is what lets an Azure OpenAI provider carry its mandatory `api-version` in `base_url`.

**Upstream headers.** Every upstream request is built the same way, in this order: the credential for the provider's format (`with_provider_auth`, or `x-api-key` plus `anthropic-version` and the client's `anthropic-*` headers), the protocol headers (`traceparent`, `tracestate`, `accept`), the client headers the provider allows, then the provider's static `headers`. `apply_client_and_provider_headers` in `routes.rs` owns the last two steps and is called from `proxy_request`, from the state-owner lookup and from the Conversations/Responses forwarder, so no endpoint can miss them. A provider's `headers` and `forward_client_headers` are parsed once by `ProviderConfig::upstream_headers` (the same function backs `Config::validate` and state build, so what validates is what runs) into an `Arc<UpstreamHeaders>` on `ProviderTuning`, carried on `SelectedProvider`. Static headers go through `RequestBuilder::headers`, which replaces rather than appends, so a configured value is the only one sent; values are marked sensitive. Credentials stay single-sourced: a `headers` entry naming `Authorization`, `x-api-key` or the `auth_header` is a load error (whatever the format), and `auth_header` remains the way to move the key. The client's `anthropic-*` headers are forwarded by the Anthropic arm of `proxy_request` itself, outside the allowlist. Headers oxllm owns (`authorization`, `proxy-authorization`, `x-api-key`, `x-oxllm-*`, `x-forwarded-*`, `x-real-ip`) are never forwarded from a client regardless of configuration.

**Wire formats.** Every provider has an `api` value (`openai`, the default, or `anthropic`). Each `EndpointSpec` in `routes.rs` carries the format it speaks, and `proxy_request` resolves candidates with `AppState::resolve_candidates_for`, which skips providers of the other format, so a virtual model may mix both. The format also selects the upstream auth headers (`Authorization: Bearer` vs `x-api-key` + `anthropic-version`/`anthropic-beta`), the shape of errors oxllm itself generates, and usage parsing (including `cache_read_input_tokens`/`cache_creation_input_tokens` and SSE `message_start`/`message_delta` events). The circuit breaker is format-agnostic: 429 triggers a rate-limit cooldown (honouring `retry-after`); 5xx (including 529), and transport errors are retried on the same provider until the failure threshold opens the circuit, and on Anthropic routes other 4xx are returned to the caller without failover or health penalty. An upstream that times out opens its circuit immediately: a hang costs every caller a full timeout, so waiting for the failure threshold would multiply that cost. Each (provider, model) pool entry is tried at most once per request, so a provider listed twice with different models falls back from its first entry to its second. Bodies are forwarded verbatim apart from the `model` rewrite; OpenAI-to-Anthropic translation is a possible follow-up.

All public endpoints (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`) return CORS headers (`Access-Control-Allow-Origin: *`) and include an `x-request-id` correlation header on every response. When `server.api_keys` is configured, public endpoints require a matching `Authorization: Bearer <key>` (compared in constant time); admin routes remain localhost-only regardless.

---

## 3. Technical Specification

### 3.1. In-Memory State & Circuit Breaker Logic
The core application state wraps an active provider pool in an asynchronous read/write lock (`Arc<RwLock<Vec<ProviderState>>>`).

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CircuitState {
    Closed,                  // Healthy, accepting traffic
    Open { until: Instant }, // Tripped due to 429/5xx, bypassing provider
    HalfOpen,                // Cooldown expired, sending a single probe request
}

pub struct ProviderState {
    pub name: String,
    pub base_url: Url,
    pub api_key: String,
    pub models: Vec<String>,
    pub api: ApiFormat,                 // openai | anthropic
    pub tuning: ProviderTuning,         // per-provider circuit / first-byte overrides
    // Provider scope: reachability (connect failures, 429)
    pub circuit: Arc<RwLock<CircuitState>>,
    pub rate_limited_until: Arc<RwLock<Option<Instant>>>,
    pub consecutive_failures: Arc<RwLock<u32>>,
    pub last_attempt_time: Arc<RwLock<Option<Instant>>>,
    pub probe_in_flight: Arc<AtomicBool>,
    // Model scope: timeouts, 5xx/529, broken streams, per upstream model
    pub model_health: Arc<ModelHealthMap>,
    pub requests: AtomicU64,
    pub successes: AtomicU64,
    pub tokens_input: AtomicU64,
    pub tokens_output: AtomicU64,
    pub manual_disabled: AtomicBool,    // set via admin endpoints
}
```

#### Adaptive Logic & Circuit Breaker Rules:
1.  **The Handshake Guard**: A request resolves its virtual model to an ordered list of pool entries (provider, upstream model), then selects the first entry where both the provider scope and the model scope are `Closed` (or `HalfOpen` with no active `probe_in_flight`) and not rate-limited. Each entry is tried at most once per request. Nested virtual models are flattened when state is built, so this loop only ever sees leaf entries.
2.  **Thundering Herd Defense**: When a provider's `Open` cooldown expires:
    * The provider transitions to `HalfOpen`.
    * The first request that selects it flags `probe_in_flight = true` atomically via `.compare_exchange()`.
    * Any concurrent requests that hit the gateway *while* the probe is in-flight will bypass this provider and fall back to the next available provider.
    * If the probe succeeds: transition `circuit = CircuitState::Closed`, reset `consecutive_failures = 0`, and reset `probe_in_flight = false`.
    * If the probe fails: increment `consecutive_failures`, trip `circuit = CircuitState::Open { until: Instant::now() + longer_cooldown }`, and reset `probe_in_flight = false`.
3.  **Connection & Handshake Timeouts**: A strict upstream timeout (defaulting to 5 seconds) is established. If a provider takes longer than this to complete its initial connection or headers handshake, it is treated as a `5xx` connection failure, triggering immediate failover.
4.  **Initial Failure Handling (Reactive)**: If the initial connection handshake or headers return a `429 Too Many Requests` or `5xx Server Error`:
    * Parse the upstream response headers for `retry-after`.
    * Set `rate_limited_until = Instant::now() + extracted_duration`.
    * Increment `consecutive_failures`. If failures >= 3, set `circuit = CircuitState::Open { until: Instant::now() + Duration::from_secs(60) }`.
    * Immediately drop the connection to this upstream, advance the loop index, and dispatch to the next available provider.
5. **Mid-Stream Fallback**: If an upstream accepts the connection with a `200 OK` and fails mid-stream during an SSE event transfer, the proxy will transparently forward the disconnect to the downstream agent. As of v0.1.9, streaming success feedback is deferred until stream completion, and mid-stream failures ARE counted as failures (incrementing `consecutive_failures`). The proxy does not attempt to hot-swap upstreams mid-flight to avoid corrupted JSON token streams.
6. **Session Affinity**: requests carrying a session key (`x-session-id` header, or the body's `prompt_cache_key`) are pinned to a provider in a bounded LRU table (default 1024 entries, 15-minute idle TTL). A pin is honoured only while its provider passes health checks; otherwise routing falls through to policy ordering and the session re-pins to the new provider. This keeps upstream prefix caches warm. Keyless requests are never pinned.
7. **Latency-Aware Ordering (`fastest` policy)**: A virtual model configured with `policy = "fastest"` orders its healthy candidates by an EWMA of observed time-to-first-byte, bucketed into 20% bands. Candidates within the same band keep their configured order (anti-flap), every 20th request rotates the order so demoted providers are still sampled (exploration), and unmeasured providers sort first so new additions are tried immediately. Health checks always apply before ordering. The default `priority` policy keeps strict configuration order.

### 3.2. Configuration Schema & Hot Reloading
Configuration is declared in a single `config.toml` file (avoiding deprecated YAML dependencies).

```toml
# config.toml

[server]
host = "127.0.0.1"
port = 8080
otel_endpoint = "http://127.0.0.1:4318"
upstream_timeout_secs = 5 # Strict timeout for connecting & receiving upstream headers
api_keys = []            # Non-empty gates /v1/* behind Authorization: Bearer <key>
# session_affinity_header = "x-session-id"  # Session key source ("" disables)
# session_affinity_ttl_secs = 900           # Idle pin lifetime
# session_affinity_capacity = 1024          # Max concurrent session pins (LRU)
# response_affinity_ttl_secs = 2592000      # Responses API id -> provider pin lifetime (30 days)
# response_affinity_capacity = 4096         # Max tracked Responses API ids (LRU)

[[providers]]
name = "google-ai-studio"
enabled = true
base_url = "https://generativelanguage.googleapis.com/v1beta/openai"
api_key = "${AI_STUDIO_KEY}" # Supports raw string or environment variable mapping
models = ["gemini-2.5-flash"]

[[providers]]
name = "groq"
enabled = true
base_url = "https://api.groq.com/openai/v1"
api_key = "${GROQ_KEY}"
models = ["llama-4-scout", "deepseek-r1-distill"]

[[providers]]
name = "sambanova"
enabled = true
base_url = "https://api.sambanova.ai/v1"
api_key = "${SAMBANOVA_KEY}"
models = ["llama-3.3-70b-instruct"]

[virtual_models]
llama-3.3-70b = [
  { provider = "sambanova", model = "llama-3.3-70b-instruct" },
  { provider = "groq", model = "llama-3.3-70b-versatile" }
]
complex-free = [
  { provider = "groq", model = "deepseek-r1-distill" },
  { provider = "sambanova", model = "llama-3.3-70b-instruct" },
  { provider = "google-ai-studio", model = "gemini-2.5-flash" }
]

# Optional: routing policy per virtual model. Omitted means "priority"
# (strict configuration order). "fastest" orders healthy candidates by
# measured EWMA time-to-first-byte in 20% bands.
[policies]
complex-free = "fastest"
```

#### Reloading Mechanism
Three triggers share one reload path (parse, validate, swap):
* **Config File Watching:** The daemon polls the config file's bytes every 2 seconds (disable with `server.watch_config = false`) and hot-reloads when they change, so edits take effect without a manual step. A broken edit is reported once and the previous config keeps serving.
* **POSIX Signal Handling:** The application listens for a `SIGHUP` signal.
* **HTTP Reload Endpoint:** A `POST /reload` endpoint (localhost-restricted) triggers the same logic and returns a 400 with the reason when the new config is rejected.
* **Action:** Upon any trigger, the configuration file is re-parsed. New keys or target providers are mapped into a fresh `Vec<ProviderState>`, and the pointer is safely updated using a `tokio::sync::watch` channel, maintaining current uptime for connected clients.
* **State preservation:** providers that keep their name carry their circuit-breaker position, failure/rate-limit windows, counters, admin offline flag, and session-affinity pins across the swap — a config edit no longer resets failover state. Server fields that only apply at startup (`port`, `host`, `bind_family`, `otel_endpoint`, affinity TTL/capacity, `shutdown_timeout_secs`, `max_body_bytes`, `watch_config`) are diffed and reported as "restart required" warnings in the reload response and logs.

---

## 4. Telemetry Layer & Trace Context Propagation

`oxllm` interacts with the `otelite` collector by pushing standard asynchronous OTLP/HTTP JSON payloads over port `4318`. 

### 4.1. W3C Trace Context Propagation
To enable seamless end-to-end trace auditing, `oxllm` participates in trace propagation:
* Extracts the incoming `traceparent` and `tracestate` HTTP headers from downstream client requests.
* **Root Context Synthesis** *(planned, not yet implemented)*: If the incoming request has no active `traceparent`, `oxllm` should generate a valid root trace context before forwarding to `otelite` to maintain absolute continuous tracking.
* Safely parses trace metadata via hex-decoding trace IDs (`[u8; 16]`) and span IDs (`[u8; 8]`), attaching context using `with_parent_context()`.
* Inject W3C Trace Context headers into upstream requests to the selected provider.
* Pushes standard parented spans to `otelite` so developers get continuous trace chains.

### 4.1.1. Request Correlation (`x-request-id`)
Every response includes an `x-request-id` header containing a unique correlation ID. This header is generated at the earliest point in the request pipeline and is present even when no upstream provider is reached (e.g., on validation errors or when all providers are unavailable). Clients can use this ID to correlate logs, traces, and responses.

### 4.2. Bounded Backpressure Safety
To protect against Out-Of-Memory (OOM) situations on memory-constrained edge routers, telemetry is funneled through a **bounded channel** (size `1024`). Telemetry is sent via a non-blocking `try_send` strategy. If the collector is down or lagging and the buffer fills up, telemetry payloads are gracefully dropped to prioritize routing stability over complete logs.

### 4.3. Metrics Framework
The agent must configure the following standard metrics:

* `llm_proxy.provider.status` (Gauge): Emits `0` for healthy, `1` for rate-limited cooldown, `2` for circuit-breaker tripped. Attributes: `provider.name`.
* `llm_proxy.request.duration` (Histogram, ms): Total lifecycle duration of the transaction. Attributes: `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model`. Explicit buckets run from 5 ms to 10 minutes: the OTel defaults stop at 10 s, and a slow LLM call then lands in the +Inf overflow bucket, which some backends (otelite) refuse to store.
* `llm_proxy.tokens.consumed` (Counter): Cumulative count of tokens processed. Same attributes plus `type` (`input` or `output`).
* The exporter's base `otel_endpoint` is extended per signal (`/v1/traces`, `/v1/metrics`); the OTLP/HTTP exporter would otherwise POST to the collector root and every export would 404.

### 4.4. Semantic Span Attributes
Every routed transaction generates an OpenTelemetry Span containing the official GenAI Semantic Conventions:

```json
{
  "trace_id": "...",
  "span_id": "...",
  "name": "oxllm.transaction",
  "attributes": {
    "gen_ai.operation.name": "chat",
    "gen_ai.provider.name": "groq",
    "gen_ai.request.model": "llama-4-scout",
    "gen_ai.usage.input_tokens": 1420,
    "gen_ai.usage.output_tokens": 312,
    "proxy.attempts_required": 2,
    "proxy.route": "smart",
    "proxy.request_id": "oxllm-3dc05f6228e58f0a"
  }
}
```

---

## 6. Stateful Conversation APIs

### 6.1. Current design: provider-pinned passthrough

The OpenAI Responses and Conversations APIs hold conversation state upstream (`previous_response_id`, `conversation`, conversation objects and their items). That state exists only on the provider that created it, which conflicts with failover. oxllm keeps itself stateless and treats those ids as hard routing constraints:

* `EndpointSpec::stateful` marks the generation-style routes (`responses`, `responses/compact`, `responses/input_tokens`, `conversations` create). On success, `proxy_request` records `id` and `conversation.id` from the body (non-streaming) or from the `response.created` SSE event (streaming, via `SseUsageScanner`) in `AppState::response_affinity`, a separate `SessionAffinity` table with a 30-day TTL and 4096-entry LRU cap. It survives hot reloads but not restarts.
* `EndpointSpec::model` (`ModelField`) covers bodies without a required `model`: `Optional` for compact/input_tokens, `Absent` for conversation create, where the route comes from the `x-oxllm-model` header or `server.default_model` and the body is never rewritten.
* A request referencing a recorded id has its candidate list cut to the owning provider before the failover loop runs. It still gets the circuit-breaker checks, but exhausting that one provider returns 502; it never moves elsewhere.
* An id with no record triggers `discover_state_owner`: a `GET /{responses|conversations}/{id}` against each candidate provider (skipping offline ones and those with an open provider circuit, with no circuit feedback), pinning the first 2xx. This rebuilds the table lazily after a restart, so long-lived conversations survive one. Each lookup costs at most one round trip per provider, and only on the first request naming an unknown id.
* Sub-resource calls (`forward_to_state_owner`) bypass the pool loop entirely and go to the owner, with ids and item ids restricted to `[A-Za-z0-9_-]` before being joined onto the upstream URL. Deleting the object itself drops its record.

Session pins (§3.2) are soft hints for cache warmth; response pins are hard because an id is meaningless anywhere else. The two tables are kept separate so session churn cannot evict a conversation.

### 6.2. Future option: proxy-owned state

A possible later change is for oxllm to own the conversation history, so stateful requests regain failover. Notes for whoever picks this up:

* **Mechanism.** Store each request's input items and the response's output items keyed by the returned id (or an oxllm-minted id). On a follow-up, expand `previous_response_id` into the full item list and send a stateless request (`store: false`) to any provider in the pool. The client-facing id must then be oxllm's, not the upstream's, and sub-resource endpoints are served from the local store.
* **Storage.** Needs durable storage with retention and garbage collection. `rusqlite` pulls in C (a problem for the musl/OpenWrt target); `redb` is pure Rust. Flash-backed edge devices also need write-volume limits.
* **Isolation.** Stored conversations must be scoped to the inbound API key so one client cannot read or continue another's. With `server.api_keys` empty this has no meaningful boundary.
* **Semantics to replicate.** Output item types (messages, reasoning items including encrypted reasoning, function calls and outputs), `instructions` not carrying over between turns, `truncation`, `store`, `background` responses and cancellation, and the Conversations API's long-lived objects.
* **Translation.** To fail over to providers that only speak chat completions or Anthropic Messages, Responses items need translating to those formats and back. oxllm forwards bodies verbatim today; this would be its first body translation and the largest single piece of work.
* **Hard limits.** Hosted tools (`file_search`, `code_interpreter`, `web_search`, vector stores, uploaded `file_id`s) execute on, and reference objects held by, one vendor. Those requests stay pinned whatever the design.
* **Cost.** It turns a stateless edge proxy into a stateful service that holds sensitive user data. Worth doing only if clients need failover and cannot resend history themselves; for most clients `store: false` with full history is the simpler answer and already works.

The OpenAI Assistants API (`/assistants`, `/threads`, runs) is out of scope for both designs: OpenAI shut it down on 2026-08-26, with Responses and Conversations as its replacement.

Anthropic's equivalent, the Managed Agents sessions API (`/v1/sessions`, beta), is not proxied either. It is a server-hosted agent runtime (sessions bound to agents and environments, event streams, tool execution in a managed sandbox) rather than a model API, so a routing proxy has little to add. If needed, it fits the same provider-pinned pattern: record session ids from `POST /v1/sessions`, then pin `/v1/sessions/{id}/**` to the owner.

## 7. Execution & Lifecycle Management

### 7.1. Command Line Interface (CLI)
The binary supports clean POSIX subcommands for daemon management and operational debugging:
* `oxllm serve --config /path/to/config.toml` (Starts the proxy. Use `-v` for per-request routing info, `-vv` for full trace.)
* `oxllm validate --config /path/to/config.toml` (Parses configuration syntax, resolves environment variables, checks upstream network paths, then exits)
* `oxllm status` (Queries the running daemon over `--host`/`-p PORT` — default `127.0.0.1:8080`, `OXLLM_HOST`/`OXLLM_PORT` — and prints the virtual model routing table plus per-provider counters)
* `oxllm stop` (Gracefully stops the daemon via SIGTERM — drains in-flight SSE streams before exiting)
* `oxllm reload` (Asks the running daemon to reload via `POST /reload` on `-p PORT` (default 8080); prints the daemon's error and exits non-zero if the config is rejected or no daemon is running. `--pid <pid>` signals a chosen process with SIGHUP instead)

### 7.2. Admin Route Protection
To prevent external network actors from auditing provider credentials or configurations, all administrative endpoints (like `/status`, `/health`, `/reload`, `/admin/tail`, and `/admin/providers/*`) are **localhost-restricted**. `/admin/tail` streams recent request records (metadata only) over SSE for `oxllm tail`. The `localhost_only` middleware accepts both IPv4 loopback (`127.0.0.1`) and IPv6-mapped IPv4 addresses (e.g., `::ffff:127.0.0.1`, added in v0.1.8). External callers receive an immediate `403 Forbidden`.

### 7.3. Cross-Origin Resource Sharing (CORS)
All public endpoints (`/v1/chat/completions`, `/v1/embeddings`, `/v1/models`) return
CORS headers allowing cross-origin requests from any origin. This enables browser-based
OpenAI SDKs (JavaScript, Vercel AI SDK) to call the proxy directly.

### 7.4. Daemon Configuration (Service Mode)

`oxllm install` automates this as a **user-level** service (launchd agent at
`~/Library/LaunchAgents/org.oxllm.proxy.plist` on macOS, systemd user unit at
`~/.config/systemd/user/oxllm.service` on Linux): it validates the config,
writes the unit pointing at the current binary, loads it, and prints
verification hints. `oxllm uninstall` stops and removes it. Replacing an
existing installation requires `--force`. Note that a service does not
inherit your shell environment, so `${VAR}` config references need
`launchctl setenv` (macOS) or `Environment=` in the unit (Linux) — `install`
warns when it detects them.

The hand-written units below remain the reference for system-level installs
and edge platforms (OpenWrt/musl init scripts) where the subcommand does not
apply.

#### macOS Lifecycle (`/Library/LaunchDaemons/org.oxllm.plist`)
```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>org.oxllm.proxy</string>
    <key>ProgramArguments</key>
    <array>
        <string>/usr/local/bin/oxllm</string>
        <string>serve</string>
        <string>--config</string>
        <string>/etc/oxllm/config.toml</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>StandardOutPath</key>
    <string>/var/log/oxllm.log</string>
    <key>StandardErrorPath</key>
    <string>/var/log/oxllm.err</string>
</dict>
</plist>
```

#### Linux Lifecycle (`/etc/systemd/system/oxllm.service`)
```ini
[Unit]
Description=Oxide LLM Proxy
After=network.target

[Service]
Type=simple
ExecStart=/usr/local/bin/oxllm serve --config /etc/oxllm/config.toml
ExecReload=/bin/kill -HUP $MAINPID
Restart=on-failure
RestartSec=5s
MemoryMax=50M
CPUWeight=100

[Install]
WantedBy=multi-user.target
```
