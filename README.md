# `oxllm` 🦀 (Oxide LLM Proxy)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Rust](https://img.shields.io/badge/Rust-1.85.1%2B-orange.svg)](https://www.rust-lang.org/)
[![CI](https://github.com/planetf1/oxllm/actions/workflows/ci.yml/badge.svg)](https://github.com/planetf1/oxllm/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/oxllm.svg)](https://crates.io/crates/oxllm)

`oxllm` (Oxide LLM Proxy) is an ultra-minimalist, high-resilience adaptive routing LLM gateway written in Rust. It exposes an OpenAI-compatible interface, proxying requests to a tiered fallback pool of LLM providers with automatic rate-limit detection, circuit breakers, and failover.

Built to operate entirely in memory with zero local disk persistence, `oxllm` is optimized for resource-constrained edge devices (like OpenWrt routers), developer workstations, and background daemons. The **stripped release binary is ~2.6 MB** and idle RAM usage is **~14 MB**.

---

## ⚡ At a Glance

```bash
brew install planetf1/tap/oxllm          # or: cargo install oxllm
oxllm serve --config config.toml         # starts on http://127.0.0.1:8080
```

```bash
# OpenAI-compatible chat (works with any OpenAI SDK)
curl -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "smart", "messages": [{"role": "user", "content": "Hello"}]}'

# Anthropic SDK / Claude Code
curl -X POST http://127.0.0.1:8080/v1/messages \
  -H "anthropic-version: 2023-06-01" \
  -H "content-type: application/json" \
  -d '{"model": "claude", "max_tokens": 256, "messages": [{"role": "user", "content": "Hello"}]}'

# Check status — no collector needed
oxllm status
```

See [Quick Start](#-quick-start) for the full setup walkthrough including provider config.

---

## 🗺️ API Surface

oxllm proxies three API families. Each route applies the same circuit breaking,
failover, and session affinity regardless of which family it belongs to.

| Route | Method(s) | API family | Notes |
|---|---|---|---|
| `/v1/chat/completions` | POST | OpenAI | Streaming (SSE) and non-streaming |
| `/v1/completions` | POST | OpenAI | Fill-in-the-middle / editor autocomplete |
| `/v1/embeddings` | POST | OpenAI | |
| `/v1/models` | GET | OpenAI + Anthropic | Returns combined shape; works with both SDKs |
| `/v1/messages` | POST | Anthropic | SSE streaming; Anthropic SDK, `pi`, Claude Code |
| `/v1/messages/count_tokens` | POST | Anthropic | |
| `/v1/responses` | POST | OpenAI stateful | SSE streaming |
| `/v1/responses/{id}` | GET, DELETE | OpenAI stateful | Provider-pinned by id |
| `/v1/responses/{id}/{action}` | GET, POST | OpenAI stateful | e.g. `/cancel`, `/input_items` |
| `/v1/responses/compact` | POST | OpenAI stateful | |
| `/v1/responses/input_tokens` | POST | OpenAI stateful | |
| `/v1/conversations` | POST | OpenAI stateful | |
| `/v1/conversations/{id}` | GET, POST, DELETE | OpenAI stateful | Provider-pinned by id |
| `/v1/conversations/{id}/items` | GET, POST | OpenAI stateful | |
| `/v1/conversations/{id}/items/{item_id}` | GET, DELETE | OpenAI stateful | |
| `/v1/decisions` | POST | OpenAI Decisions API | Predicate/choice/score questions; vLLM 0.33+ and OpenAI `gpt-6-luna` |
| `/v1/systemone` | POST | llama.cpp decisions | Typed choice/score questions (llama.cpp only) |
| `/status` | GET | Admin (localhost) | JSON + table; also `oxllm status` CLI |
| `/admin/tail` | GET | Admin (localhost) | SSE stream of recent requests |
| `/reload` | POST | Admin (localhost) | Hot-reload config; also `SIGHUP` |

**Provider routing**: a virtual model entry's `api` field (`"openai"` default, `"anthropic"`) determines which routes it handles. A request only reaches providers whose `api` matches; mismatched entries in a pool are skipped automatically.

### 📨 Header Forwarding

Every upstream request is built the same way, so you can predict what a
provider receives. Headers are added in this order, and a later step replaces
an earlier header of the same name:

1. **The provider's key.** `Authorization: Bearer <api_key>` for `api = "openai"`
   (or the raw key in `auth_header`), and `x-api-key` plus `anthropic-version`
   for `api = "anthropic"`. The client's own `authorization` and `x-api-key`
   are never passed on.
2. **Protocol headers**, when the client sent them: `traceparent`, `tracestate`
   and `accept`. On the Anthropic path also the client's `anthropic-version`
   (default `2023-06-01`) and every other `anthropic-*` header, which keeps
   `anthropic-beta`, prompt caching and extended thinking working.
3. **Client headers this provider allows**: by default every `x-*` header
   except the ones oxllm owns, or exactly the `forward_client_headers` list.
4. **The provider's own `headers`**, last, so they win.

Steps 1 and 2 are not affected by `forward_client_headers`. A failover target
repeats the whole sequence with *its* configuration, so each provider gets its
own `headers`, and a client header reaches a target only if that target allows
it.

**Never forwarded from a client**, whatever the configuration: `authorization`
and `proxy-authorization` and `x-api-key` (oxllm's own credentials), `x-oxllm-*`
(routing hints), `x-forwarded-*` and `x-real-ip` (the client's network path, not
the vendor's), and `host`, `content-length`, `content-type` and the other
connection-framing headers (the HTTP client sets them). To send one of the
network-path headers anyway, set it in the provider's `headers`; the value is
then fixed per provider.

#### Provider headers

Use `headers` to send fixed headers to one provider (vendor attribution, a
gateway tenant, a custom `User-Agent`), and `forward_client_headers` to choose
which client headers it sees.

```toml
[[providers]]
name = "openrouter"
enabled = true
base_url = "https://openrouter.ai/api/v1/"
api_key = "${OPENROUTER_API_KEY}"
models = ["anthropic/claude-sonnet-4"]
# OpenRouter's optional attribution headers. ${VAR} expands like any config value.
headers = { "HTTP-Referer" = "https://example.com", "X-Title" = "my-app" }
# Send this provider exactly these client headers (default: every x-* header).
forward_client_headers = ["x-session-id", "user-agent"]
```

With that provider, a client sending `Authorization: Bearer <oxllm key>`,
`x-session-id: s1`, `x-other: 1`, `x-oxllm-model: smart`,
`x-forwarded-for: 203.0.113.9`, `user-agent: opencode/1.0`, `accept: application/json`
and a `traceparent` results in an upstream request carrying:

```
Authorization: Bearer <the provider's api_key>     step 1 (the client's key is dropped)
accept: application/json, traceparent: ...         step 2
x-session-id: s1, user-agent: opencode/1.0         step 3 (the allowlist)
HTTP-Referer: https://example.com, X-Title: my-app step 4
```

`x-other` is withheld by the allowlist; `x-oxllm-model` and `x-forwarded-for`
are never forwarded. Without `forward_client_headers`, `x-other` and
`x-session-id` would both pass and `user-agent` would not.

#### Azure OpenAI

Azure puts the deployment in the URL path, requires an `api-version` query
parameter on every request, and takes the key in an `api-key` header. oxllm
supports all three: a query string on `base_url` is kept (and merged with the
client's own query on forwarded Conversations calls), and `auth_header` moves
the key. Give each deployment its own provider, and keep the `/` before the `?`:

```toml
[[providers]]
name = "azure-gpt4o"
enabled = true
base_url = "https://my-resource.openai.azure.com/openai/deployments/gpt-4o/?api-version=2024-10-21"
api_key = "${AZURE_OPENAI_API_KEY}"
auth_header = "api-key"
models = ["gpt-4o"]
```

A chat request then reaches
`https://my-resource.openai.azure.com/openai/deployments/gpt-4o/chat/completions?api-version=2024-10-21`
with `api-key: <key>` and no `Authorization` header.

The rules:

- **`headers` apply to every request the provider receives**: chat,
  completions, embeddings, `/v1/messages`, Responses, and the Conversations
  and Responses-by-id calls. Those last calls carry no client headers, so only
  `headers` applies to them.
- **A `headers` entry replaces a same-named header** (`accept`,
  `anthropic-version`, `traceparent`, a forwarded client header), so exactly
  one value is sent.
- **The key has one home.** `headers` cannot name `Authorization`, `x-api-key`
  or the provider's `auth_header`; use `api_key` for the key and `auth_header`
  to move it. Framing headers (`Host`, `Content-Length`, `Content-Type`,
  `Transfer-Encoding`, ...) are rejected too.
- **Names are case-insensitive.** Two `headers` entries that differ only in
  case are an error. Names in `forward_client_headers` that differ only in
  case are treated as one.
- **`forward_client_headers`**: unset means every `x-*` header except the
  oxllm-owned ones. A list means exactly those headers, of any name (not only
  `x-*`), and `[]` means none. Entries may not name anything oxllm owns, a
  framing header, or the `auth_header`.
- **A session header such as `x-session-id` is an ordinary client header.**
  By default it reaches every provider, failover targets included. Use a
  per-provider `forward_client_headers` to scope it.
- **Validation happens at load and on reload.** An invalid name, value, or
  forbidden entry fails `oxllm validate` and rejects a hot reload (the old
  config keeps serving); the error names the provider and header but never
  prints a value, since values may be secrets.

---

## 🚀 Key Features

* **Zero-Disk Dependency**: No SQLite, local caching, or file write operations during routing. State is strictly in memory.
* **&lt;2ms Routing Overhead**: Lock-free concurrency across routing loop, counters, and probe permits. Verified by CI benchmark.
* **Adaptive Circuit Breaker**: Strict `HalfOpen` state machine with lock-free `probe_in_flight` atomic check-and-set. Rate limits and server errors trip per-provider circuits with exponential backoff. Idle-based penalty decay automatically rehabilitates providers.
* **Tiered Failover**: Configure fallback chains across multiple providers. If the primary returns 429 or 5xx, the proxy transparently cascades to the next. Per-target `priority` states the preference explicitly instead of implying it from array order.
* **Decision-Model Endpoint**: `POST /v1/systemone` routes llama.cpp decision models (typed choice/score questions answered in one forward pass) through the same provider pool — model rewrite, circuit breaking, and failover included.
* **Routing Policies**: Per-virtual-model `priority` (configuration order), `fastest` (lowest measured time-to-first-byte), or `cheapest` (lowest configured cost) selection among healthy candidates.
* **Session Affinity**: Requests carrying a session key stay on one provider while it is healthy, keeping upstream prompt-prefix caches warm. Bounded LRU, idle TTL, automatic break-and-re-pin on failure.
* **Optional Inbound Auth**: `server.api_keys` gates the public `/v1/*` routes behind constant-time `Authorization: Bearer` checks. Admin routes are always localhost-only.
* **Anthropic Messages API**: `POST /v1/messages` (SSE streaming) and `/v1/messages/count_tokens` pass through to providers marked `api = "anthropic"`, with the same circuit breaking, failover, and session affinity as the OpenAI routes. See [Anthropic Messages API](#-anthropic-messages-api).
* **Raw Completions Route**: `POST /v1/completions` (with SSE streaming) for fill-in-the-middle clients such as editor autocomplete.
* **Hot Config Reloading**: the daemon watches `config.toml` and hot-reloads on change (invalid edits are rejected, the old config keeps serving). Also available on demand via `POST /reload` or `SIGHUP` — hot-swaps the provider pool via `tokio::sync::watch` without dropping connections, preserving circuit state, counters, and session pins for providers that keep their name.
* **Model Aliases & Default Route**: `[aliases]` maps client-facing names (`gpt-4o = "smart"`) onto virtual models, and `server.default_model` routes unknown names instead of 400 — point unmodified OpenAI clients straight at it.
* **Local Stats Dashboard**: Every provider tracks request count, success count, token volumes, and last request time via lock-free atomics. Query via `oxllm status` or `curl /status` — no external collector needed.
* **Traffic Visibility**: a bounded in-memory ring of recent request records (metadata only) plus `oxllm tail` for a live stream — route, provider, attempts, status, latency, TTFT per request, no collector needed.
* **OOM-Proof Telemetry**: Bounded OTel event channel (1024 cap) with non-blocking `try_send` drops. If `otelite` is offline, telemetry degrades gracefully and the proxy keeps running.
* **DNS Fallback at Startup**: when system DNS fails to resolve a provider hostname (e.g. VPN DNS unreachable on a split-tunnel connection), oxllm queries configured nameservers directly over UDP, then `1.1.1.1` as a last resort. The fallback only activates when normal resolution fails; TLS SNI still uses the correct hostname. A warning is logged; the override clears on the next reload once DNS recovers. macOS only.
* **Provider Headers**: per-provider `headers` (fixed, replace-not-append, validated at load) and an opt-in `forward_client_headers` allowlist, applied on every upstream path. See [Provider headers](#provider-headers).
* **Broad Request Header Forwarding**: `traceparent`, `tracestate`, `accept`, and `x-*` headers (minus those oxllm owns) forwarded upstream; the Anthropic path additionally propagates `anthropic-version` and all `anthropic-*` headers, keeping prompt caching, extended thinking, and future beta features working without code changes. See [Header Forwarding](#-header-forwarding).
* **W3C Trace Context Propagation**: Extracts and injects `traceparent` headers for continuous trace spans.
* **Dual-Stack IPv4/IPv6**: Configurable via `bind_family`: `"ipv4"` (default), `"ipv6"`, or `"dual"` for both.
* **Unix-Style Environment Expansion**: Shell-style `${VAR}` replacement in TOML config values.
* **Musl Cross-Compilation**: Pure-Rust `rustls-tls` stack avoids native OpenSSL linking on edge routers.
* **OpenAI SDK Compatible** — JSON error format, CORS headers, and `x-request-id`
  correlation ID on every response. Works with official OpenAI Python and JavaScript
  SDKs, including browser-based usage.

---

## 🔐 Authentication

Outbound provider credentials live in each provider's `api_key`. Inbound auth is
opt-in: set `server.api_keys` to a list of keys and the public `/v1/*` routes will
require a matching `Authorization: Bearer <key>` header, compared in constant time.

```toml
[server]
host = "127.0.0.1"
port = 8080
otel_endpoint = "http://127.0.0.1:4318"
api_keys = ["${OXLLM_CLIENT_KEY}"]   # empty list (default) leaves the proxy open
```

Leaving it empty is appropriate for loopback-only deployments. Administrative
routes (`/status`, `/reload`, `/health`, `/admin/*`) are localhost-restricted
regardless of this setting, and a request rejected for a bad key never reaches an
upstream provider.

## 🧠 Anthropic Messages API

Clients that speak the Anthropic wire format (the Anthropic SDKs, `pi`, Claude
Code) can use `POST /v1/messages` and `POST /v1/messages/count_tokens`. Requests
are forwarded unchanged apart from the `model` rewrite, so the upstream must
speak Anthropic natively (Anthropic itself, or a LiteLLM proxy exposing
`/v1/messages`).

Mark such providers with `api = "anthropic"` (default `"openai"`, so existing
configs are unaffected). A request only ever reaches providers whose `api`
matches its route; non-matching targets in a virtual model are skipped, so one
virtual model can hold both kinds.

```toml
[[providers]]
name = "anthropic-direct"
enabled = true
base_url = "https://api.anthropic.com/v1/"   # keep the trailing slash
api_key = "${ANTHROPIC_API_KEY}"
models = ["claude-sonnet-5-5"]
api = "anthropic"

[[providers]]
name = "litellm-claude"
enabled = true
base_url = "https://litellm.example.com/v1/"
api_key = "${LITELLM_KEY}"
models = ["claude-sonnet-5-5"]
api = "anthropic"

[virtual_models]
claude = [
  { provider = "anthropic-direct", model = "claude-sonnet-5-5" },
  { provider = "litellm-claude", model = "claude-sonnet-5-5" },
]
```

```bash
curl http://127.0.0.1:8080/v1/messages \
  -H "x-api-key: $OXLLM_CLIENT_KEY" \
  -H "anthropic-version: 2023-06-01" \
  -H "content-type: application/json" \
  -d '{"model": "claude", "max_tokens": 256, "messages": [{"role": "user", "content": "Hello"}]}'
```

```python
import anthropic

client = anthropic.Anthropic(base_url="http://127.0.0.1:8080", api_key="unused-if-no-api_keys")
msg = client.messages.create(
    model="claude", max_tokens=256, messages=[{"role": "user", "content": "Hello"}]
)
```

Behaviour specific to this route:

* **Upstream auth**: `x-api-key: <provider api_key>`. See [Header Forwarding](#-header-forwarding) for the full table of which client headers are propagated upstream; the Anthropic path additionally forwards `anthropic-version` and all `anthropic-*` headers.
* **Inbound auth**: with `server.api_keys` set, `/v1/messages*` accepts the key
  as `x-api-key` or `Authorization: Bearer` (constant-time compare). The OpenAI
  routes still take Bearer only.
* **Failover**: 429 puts the provider on cooldown (honouring `retry-after`) and
  fails over at once. 5xx (including 529 `overloaded_error`) and connection
  errors are retried against the same provider until the circuit threshold, so a
  one-off blip is absorbed; a persistent failure opens the circuit and fails over. Other 4xx (auth,
  `invalid_request_error`) are returned to the caller untouched, with no failover
  and no health penalty.
* **Errors oxllm generates** (unknown model, no `anthropic` candidate, all
  providers down) use the Anthropic shape
  `{"type":"error","error":{"type":...,"message":...}}`.
* **Streaming**: SSE passes through byte-for-byte. A failure mid-stream counts
  against the provider when the stream ends; there is no hot-swap.
* **Usage**: `/status` and `oxllm tail` read `usage` from the response (or from
  `message_start`/`message_delta` events when streaming). Input tokens include
  `cache_read_input_tokens` and `cache_creation_input_tokens`; cache reads also
  feed the cached-token counter.
* **Session affinity**: `x-session-id` as usual, falling back to
  `metadata.user_id` from the body.
* **`GET /v1/models`** returns a superset of the OpenAI and Anthropic list shapes
  (`object`/`created`/`owned_by` plus `type`/`display_name`/`created_at` and
  `has_more`/`first_id`/`last_id`), so either SDK family can list models.

OpenAI-to-Anthropic body translation is not implemented; it is a possible
follow-up.

## 🧵 OpenAI Responses and Conversations APIs (stateful)

The full OpenAI Responses and Conversations surface is proxied to
`api = "openai"` providers:

* `POST /v1/responses` (SSE streaming supported), `POST /v1/responses/compact`,
  `POST /v1/responses/input_tokens`
* `GET`/`DELETE /v1/responses/{id}`, `GET /v1/responses/{id}/input_items`,
  `POST /v1/responses/{id}/cancel`
* `POST /v1/conversations`, `GET`/`POST`/`DELETE /v1/conversations/{id}`
* `GET`/`POST /v1/conversations/{id}/items`,
  `GET`/`DELETE /v1/conversations/{id}/items/{item_id}`

These APIs keep conversation state upstream: a follow-up sends
`previous_response_id` (or `conversation`) instead of resending the history.
Only the provider that created that id can resolve it, so oxllm records which
provider returned each response `id`, `conversation.id` and conversation `id`,
and sends everything that names one of those ids to that provider.

* **New state** (a response with no `previous_response_id`/`conversation`, or
  a new conversation) routes and fails over like chat completions.
* **Follow-ups naming a known id** go only to the provider holding it. If that
  provider is down, the request fails with 502. **There is no failover**: no
  other provider could continue the conversation.
* **Ids oxllm has no record of** (after a restart, created through another
  proxy, or evicted) are looked up: oxllm asks each of the route's OpenAI
  providers for the object (`GET /responses/{id}` or `/conversations/{id}`)
  and pins the first that has it. If none does, a generation routes by policy
  and the upstream's own error comes back; a sub-resource call gets 404.
* **Upstream 4xx** (other than 408 and 429) pass through verbatim, with no
  failover or health penalty, as on `/v1/messages`.
* **Choosing a model for `POST /v1/conversations`**: its body has no `model`,
  so name the virtual model in an `x-oxllm-model` header, or set
  `server.default_model`. The body is forwarded untouched. The same header is
  the fallback for `compact` and `input_tokens`, where `model` is optional.
* **Deleting** a response or conversation drops its record; deleting an item
  does not.
* **Record table**: in memory, kept across reloads, rebuilt by lookup after a
  restart. `server.response_affinity_ttl_secs` (default 30 days, matching
  OpenAI's response retention) and `server.response_affinity_capacity`
  (default 4096, LRU). Conversations don't expire upstream, so a long-idle
  conversation falls out of the table and is found again by lookup on next use.

If you need failover for multi-turn conversations, keep the client stateless:
send the full history each turn with `store: false`, or use chat completions.
The Assistants API (`/v1/assistants`, `/v1/threads`) is not proxied: OpenAI
shut it down on 2026-08-26, with Responses and Conversations as the
replacement.

## 🌐 CORS Support

All public endpoints return `Access-Control-Allow-Origin: *`
headers. Browser-based applications can call the proxy directly.

---

## 📦 Project Layout

```
oxllm/
├── Cargo.toml              # Workspace root
├── config.toml             # Multi-tier cloud provider config (6 providers)
├── crates/
│   ├── oxllm-core/         # Core: config parsing, circuit breaker, router, telemetry
│   └── oxllm/              # CLI: Axum server, routes, signal handling, admin API
├── docs/
│   ├── architecture.md     # Concurrency model, circuit breaker rules, telemetry
│   └── providers.md        # Free-tier provider guide (snapshot: 2026-05-30)
├── .github/workflows/      # CI, security, release, crates.io publish
└── dist-workspace.toml     # cargo-dist release config
```

---

## 🛠️ Installation

### 1. Homebrew (easiest — pre-compiled binary)

```bash
brew tap planetf1/homebrew-tap
brew install oxllm
```

Pre-compiled for macOS and Linux (aarch64 + x86_64). No Rust toolchain needed. Binary size: ~2.6 MB stripped.

### 2. Cargo (compiled from source)

```bash
cargo install oxllm
```

Builds from [crates.io](https://crates.io/crates/oxllm). Requires Rust 1.85.1+.

### 3. From source (latest main)

```bash
git clone https://github.com/planetf1/oxllm.git
cd oxllm
cargo build --release
./target/release/oxllm serve --config config.toml
```

### Default Config Location

`oxllm serve` looks for config in this order:
1. `--config <path>` if provided
2. `~/.config/oxllm/config.toml` (XDG base directory)
3. `./config.toml` (current directory, for development)

```bash
# Quick start with local Ollama (no API keys needed):
cp config.toml ~/.config/oxllm/config.toml
oxllm serve

# Or with cloud providers (set env vars first):
export GROQ_API_KEY="gsk_..."
export GOOGLE_API_KEY="AIza..."
cp config.toml ~/.config/oxllm/config.toml
oxllm serve

# Or install it as a persistent user service (launchd on macOS,
# systemd on Linux): starts now, at login, and restarts on failure.
oxllm install
oxllm status
# ...and when you want it gone:
oxllm uninstall
```


## 🚀 Quick Start

The primary use case is routing across **multiple free-tier cloud providers** with automatic failover.
Ollama can be added as a local fallback for testing or as a last resort.

### 1. Set up providers

The repo includes two ready-to-use configs:

- **`config.toml`** — free-tier cloud providers in two virtual model tiers (`smart`, `basic`), with a local Ollama fallback

For a local-only trial, delete the cloud providers and keep the Ollama one (no API keys needed).

For the cloud config, set your API keys (see [Provider Guide](docs/providers.md) for sign-up links):

```bash
export GROQ_API_KEY="gsk_..."
export GOOGLE_API_KEY="AIza..."
export SAMBANOVA_API_KEY="..."
export OPENROUTER_API_KEY="sk-or-..."
```

### 2. Start the proxy

```bash
oxllm serve --config config.toml
```

### 3. Test it

```bash
# Smart model (strongest available — cascades through providers on failure)
curl -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "smart", "messages": [{"role": "user", "content": "Hello"}]}'

# Basic model (fast, cheap, high rate limits)
curl -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "basic", "messages": [{"role": "user", "content": "Hello"}]}'

# Embeddings
curl -X POST http://127.0.0.1:8080/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model": "basic", "input": "hello world"}'

# Raw completions (fill-in-the-middle, e.g. editor autocomplete)
curl -X POST http://127.0.0.1:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "basic", "prompt": "def add(a, b):\n    ", "max_tokens": 16}'

# Check status — no collector needed
oxllm status
```


## ⚙️ Configuration

### Server Options

| Field | Default | Description |
|---|---|---|
| `host` | `"127.0.0.1"` | Bind address (not used when `bind_family` is `ipv6`/`dual`) |
| `port` | `8080` | Listen port |
| `otel_endpoint` | — | OTLP HTTP endpoint (e.g. `http://127.0.0.1:4318`). If unreachable, proxy starts without telemetry. Records spans with GenAI semantic attributes, 3 metrics (provider status gauge, request duration histogram, token counter), and W3C trace context propagation. See [architecture docs](docs/architecture.md#4-telemetry-layer--trace-context-propagation). |
| `upstream_timeout_secs` | `5` | Upstream request timeout in seconds |
| `bind_family` | `"ipv4"` | Address family: `"ipv4"`, `"ipv6"`, or `"dual"` (both) |
| `shutdown_timeout_secs` | `30` | Graceful-shutdown deadline after SIGTERM/SIGINT: in-flight requests drain until it expires, then the process exits anyway. `0` waits indefinitely. |
| `max_body_bytes` | `67108864` | Maximum accepted HTTP request body size. Large-context agent prompts exceed axum's 2 MiB default and were rejected with `413 Failed to buffer the request body` before routing. `0` disables the limit. Applies at startup. |
| `watch_config` | `true` | Watch the config file and hot-reload on change. Disable on flash-storage edge targets, or to make reloads strictly manual. |
| `request_log_capacity` | `256` | Recent request records kept in memory for `oxllm status` / `oxllm tail` (metadata only). `0` disables. Applies at startup. |
| `circuit_failure_threshold` | `3` | Consecutive failures before a provider's circuit opens. Lower it for twitchy free-tier upstreams. |
| `circuit_base_cooldown_secs` | `60` | Base circuit-open cooldown; doubles per failure beyond the threshold. |
| `rate_limit_fallback_secs` | `30` | Rate-limit cooldown when a 429 carries no `Retry-After`. |
| `default_model` | — | Virtual model that serves requests naming an unknown model, instead of returning 400. |

### Provider Definition

**Required fields:**

| Field | Description |
|---|---|
| `name` | Unique identifier used in virtual model entries |
| `enabled` | `true`/`false` — excluded from routing when false |
| `base_url` | Provider endpoint, trailing `/` required (`/v1/`). A query string is kept and sent on every request, e.g. Azure OpenAI's `?api-version=` (see [Azure OpenAI](#azure-openai)) |
| `api_key` | Credential; `${VAR}` env references supported |
| `models` | List of model names this provider accepts |
| `api` | `"openai"` (default) or `"anthropic"` — determines which routes this provider handles |

**Optional fields:**

| Field | Description |
|---|---|
| `upstream_timeout_secs` | Per-provider timeout override; lets a local provider fail over sooner than the server-wide default |
| `cost_per_mtok` | Cost weight for the `cheapest` routing policy |
| `first_byte_timeout_secs` | Streaming only: abandon the provider if no response headers arrive within this many seconds, opening its circuit immediately. Non-streaming ignores it (headers only arrive after the full generation) |
| `auth_header` | OpenAI-format providers only: send `api_key` raw in this header instead of `Authorization: Bearer`, e.g. `auth_header = "X-Api-Key"` |
| `headers` | Fixed headers sent on every request to this provider, e.g. `headers = { "HTTP-Referer" = "https://example.com" }`. They replace same-named headers and cannot name `Authorization`, `x-api-key` or the `auth_header`. See [Provider headers](#provider-headers) |
| `forward_client_headers` | Which client headers this provider receives: unset = every `x-*` header except oxllm-owned ones; a list = exactly those; `[]` = none. Tracing, `accept`, and `anthropic-*` headers are not affected. See [Provider headers](#provider-headers) |
| `circuit_failure_threshold` | Override the server-wide failure count before a circuit opens |
| `circuit_base_cooldown_secs` | Override the server-wide base cooldown before a half-open probe |

### Virtual Models (Fallback Chains)

Virtual models define the routing order. If a provider returns 429 or 5xx, the proxy transparently tries the next. Optional per-target fields state the routing intent explicitly:

- `priority` (lower = preferred): targets without one keep their configured order after all prioritized targets.
- `weight` (default policy only): proportional sharing among healthy targets in the same priority tier — `{ weight = 3 }` and `{ weight = 1 }` split traffic ~75/25 per request via a weighted lottery, instead of the first healthy target taking everything. Ignored by `fastest`/`cheapest`.

Configs that set neither behave exactly as before:

```toml
[virtual_models]
smart = [
  { provider = "groq-strong",  model = "llama-3.3-70b-versatile" },
  { provider = "groq-basic",   model = "meta-llama/llama-4-scout-17b-16e-instruct" },
  { provider = "ollama-fallback", model = "granite4.1:3b" },
]
```

#### Layered virtual models

Virtual models can be layered: a target of `{ virtual = "other" }` splices in another virtual model's targets, in their own order.

```toml
[virtual_models]
general-med = [{ virtual = "gemma12b" }, { virtual = "granite8b" }]   # quality order
gemma12b    = [{ provider = "omlx-local", model = "gemma-12b" }, { provider = "llamacpp-local", model = "gemma-12b-Q4" }]
granite8b   = [{ provider = "omlx-local", model = "granite-8b" }, { provider = "llamacpp-local", model = "granite-8b-Q4" }]
```

Clients ask for `general-med`; the runtime behind each model is a leaf detail you can swap without touching the tiers. A `priority` on a reference orders the whole group; a leaf reached by several paths appears once; cycles, undefined references and nesting deeper than 16 are rejected at load, `oxllm validate` and reload (a rejected reload keeps the running config). `/status` and counters show the flattened leaf targets.

### How the Routing Algorithm Works

1. A request names a virtual model (or an alias, or falls to `default_model`). Its pool is a list of **entries**: one (provider, upstream model) pair each, in routing order (see **Routing Policies**).
2. Entries are tried in order, **each at most once per request**. An entry is skipped when its provider or its model is unavailable: circuit open, rate-limited, or admin-offline. If none can take the request, the client gets a 502 (Anthropic-shaped `api_error` body on `/v1/messages`).
3. Health is tracked at two scopes. The **provider** scope is reachability: connection failures and 429s (a rate limit applies to the key, so it covers every model on the provider). The **model** scope is everything a response can say about one model: timeouts, 5xx/529, and a stream that breaks. One hanging model therefore does not take its healthy siblings on the same gateway out of rotation.
4. On success the entry's circuit closes and its failure count resets.
5. On 429 the provider is rate-limited for `retry-after` (else `rate_limit_fallback_secs`) and the request fails over immediately.
6. On a timeout the model's circuit opens **at once**: a hang costs every caller a full timeout, so waiting for `circuit_failure_threshold` victims would multiply it. Other failures (5xx, 529, connection errors) count towards the threshold (default 3); at the threshold the circuit opens for `circuit_base_cooldown_secs` x 2^(failures - threshold).
7. **HalfOpen probes**: after the cooldown a single probe request is allowed through; concurrent requests skip the entry (an atomic `compare_exchange`, no lock). A successful probe closes the circuit.
8. **Idle decay**: every 5 minutes without traffic reduces the failure count by 1; below the threshold an open circuit closes again.
9. Anthropic routes (`/v1/messages`) return 4xx other than 408/429 to the caller untouched: another provider would not fix a bad request or key, and it says nothing about provider health.

### Endpoint Capability Mismatches

Some endpoints are only supported by specific backends — `/v1/completions` FIM
requires a model with fill-in-the-middle training; `/v1/systemone` is a
llama.cpp-specific decisions API not available on hosted LiteLLM gateways or
cloud providers. When a virtual model pool mixes compatible and incompatible
providers, an incompatible provider returns a 4xx that counts as a failure,
opens its circuit, and causes a failover to the next — which may also not
support the endpoint.

The fix is to use a **dedicated virtual model** that lists only capable
providers for such endpoints, rather than routing via a general pool:

```toml
[virtual_models]
# FIM completions: only the provider whose checkpoint has FIM training.
"granite-fim" = [{ provider = "llamacpp-local", model = "granite-4.1-3b-fim" }]

# /v1/systemone: only llama.cpp backends.
"decisions-model" = [{ provider = "llamacpp-local", model = "granite-4.1-8b" }]
```

If you accidentally route an unsupported endpoint to a provider, the circuit
breaker will open it after `circuit_failure_threshold` failures (default 3),
so it will stop receiving traffic — but those first few requests will return
errors to callers. Avoid this by ensuring every virtual model's listed providers
all support the endpoint you intend to call.

### Routing Policies

By default a virtual model uses `priority`: strict configuration order with the
health checks above. Alternatives, set per virtual model:

```toml
[policies]
smart = "fastest"     # lowest measured EWMA time-to-first-byte
budget = "cheapest"   # lowest cost_per_mtok, latency breaking ties
```

Under `fastest`, each provider's time-to-first-byte is tracked as an EWMA and
candidates are ordered by it in 20% bands — a provider must be meaningfully
faster to move up, so near-ties keep their configured order and do not flap on
noise. Every 20th request rotates the order so a demoted provider is still
sampled, and unmeasured providers sort first so a newly added one is tried
immediately rather than starved. Health checks (circuit breaker, rate limits,
manual overrides) apply before ordering in all cases.

### Decision Routing (`policy = "decision"`)

A decision virtual model classifies each new user turn with a decision model
(served through `/v1/systemone`) and routes the request to the virtual model
mapped to the winning outcome. Clients with no router of their own can then
send `model = "auto"` and get a pool chosen per request. Each outcome is an
ordinary virtual model, so it keeps its own policy and failover. Outcome
pools that mix wire formats are handled: an outcome with no provider for the
requesting client's format degrades to the fallback outcome (reason
`outcome_unavailable` in the request log), the gap is warned about at load
time and shown in `/status`, and any number of named decision routers can
coexist (`auto`, `docs`, ...), each with its own question and outcome chains.
Full design and failure modes:
[docs/decision-routing.md](docs/decision-routing.md).

The `judge` key names a virtual model, not a URL: it needs its own
`[[providers]]` entry and a `[virtual_models]` entry, so a complete setup is
three blocks before the `[decision.<name>]` table. That is what buys the
judge real failover and circuit breaking — a dead judge instance fails over
to the next pool entry like any other route, rather than taking the whole
policy down.

```toml
[policies]
auto = "decision"

[virtual_models]
judge    = [{ provider = "decision-host", model = "decision-model" }]
easy     = [{ provider = "small-host", model = "small-model" }]
standard = [{ provider = "mid-host",   model = "mid-model" }]
complex  = [{ provider = "big-host",   model = "big-model" }]
auto     = []                  # a decision model has no targets of its own

[decision.auto]
judge      = "judge"           # virtual model that serves /v1/systemone
fallback   = "standard"        # used whenever the judge cannot decide
timeout_ms = 1500              # judge budget; exceeding it degrades

[decision.auto.outcomes]       # outcome name -> virtual model
easy     = "easy"
standard = "standard"
complex  = "complex"

[decision.auto.min_probability]   # optional: a weak "complex" goes to fallback
complex = 0.6

[decision.auto.question]
instructions = "Classify the software-engineering request in `prompt`."
[decision.auto.question.criteria]  # ORDER IS LOAD-BEARING
easy     = "Factual Q&A, lookups, trivial one-line edits, status checks"
standard = "Ordinary features, fixes, reviews, bounded refactors"
complex  = "Design decisions, cross-cutting changes, hard debugging, architecture"
```

Optional keys: `max_chars`, `context_tags` (default `context`,
`system-reminder`, `memory`: injected blocks stripped before judging, matched
pairs only), `tie_break`, `hysteresis_margin` (default 0.2), `temperature`
(0 to 2, sent to the judge; absent sends none).

Any number of decision models can coexist, each with its own question,
outcomes and judge; `[aliases]` and `server.default_model` can point clients
at any of them.

Behaviour, and what to know before relying on it:

- **Only new user turns are classified.** Tool-result continuations reuse the
  session's outcome. A judge failure, timeout, busy slot or unusable answer
  degrades to `fallback`; the request itself never fails because of the judge.
- **Sessions stick** to their outcome until a challenger beats it by
  `hysteresis_margin`, because a switch re-bills the upstream prompt cache.
- **Give the judge its own provider entry with a short
  `upstream_timeout_secs`.** A judge shared with slow chat models inherits
  their timeout, so a hung judge stalls every new turn for that long (oxllm
  warns at load). A judge that answers just after `timeout_ms` keeps its
  circuit closed and degrades every turn; watch the judge latency metrics.
- **Every outcome pool should speak the client's wire format.** oxllm does
  not translate between OpenAI and Anthropic formats, so a client on
  `/v1/chat/completions` can only be served by outcomes whose pools hold
  `api = "openai"` providers, and a `/v1/messages` client only `api =
  "anthropic"` ones. A decision that lands on a pool with no matching
  provider degrades to the fallback outcome for that request (reason
  `outcome_unavailable` in the request log), warns at load time, and lists
  the gap as `outcome_gaps` on the route in `/status`. The request only
  fails, with a 400 naming both outcomes and the format, when the fallback
  also lacks the format. Prefer one format per router: mixed-format tiers
  work, but every degraded request is served by the fallback tier, not the
  one the judge chose.
- **One question per router.** The judge answers a single choice question, so
  combined axes (difficulty plus "is this documentation?") must be one flat
  question, or chained routers (one extra judge call per level). A chained
  router cannot be the `fallback` target: the degraded path must terminate.
- **The judge sees only the current message** (stripped of injected context),
  not the previous message or the session's current outcome, so thresholds
  tuned against a judge that receives them do not transfer: calibrate against
  your own traffic.
- Observability: `/status` shows, on the decision route, per-outcome and
  per-reason request counts and judge latency (`decision_stats`: count, mean,
  p50, p95), next to `outcome_gaps`; the counts reset when the config reloads.
  The same data also goes out as OTel metrics (`llm_proxy.decision.*`, which
  persist across reloads). Request records carry a `decision` field
  (`oxllm tail` shows `auto->complex (judged)`), and a `/status` problem
  appears after repeated judge failures.

### Model Aliases

Point unmodified OpenAI clients at oxllm without editing their model lists:
requests for an alias name route to its target virtual model, and `GET
/v1/models` lists the aliases alongside their targets.

```toml
[aliases]
gpt-4o = "smart"
gpt-4o-mini = "fast"
```

`server.default_model` goes one step further and routes *any* unknown model
name to a chosen virtual model instead of returning 400 — useful for clients
whose model names you do not control.

### Hot-Reload State Preservation

A reload (config-file change, `oxllm reload`, or SIGHUP) keeps runtime state
for every provider that keeps its name: circuit-breaker position, failure and
rate-limit windows, request/token counters, admin offline overrides, and
session-affinity pins. Editing the config mid-incident no longer re-enables a
provider you took offline or resets failover history. Server-level fields
that cannot be hot-swapped (`port`, `host`, `bind_family`, `otel_endpoint`,
affinity TTL/capacity, `shutdown_timeout_secs`, `max_body_bytes`, `watch_config`) produce an
explicit "restart required" warning in the reload response and logs.

### Session Affinity

Requests that carry a session key stick to one provider while it stays
healthy, so upstream prompt-prefix caches stay warm (a cold provider re-pays
prompt processing on every turn). The key is taken from the `x-session-id`
header (configurable via `server.session_affinity_header`, or `""` to disable
header affinity) with the request body's `prompt_cache_key` as fallback. Pins
expire after 15 minutes idle (`session_affinity_ttl_secs`) and the table is
bounded (`session_affinity_capacity`, default 1024, LRU eviction). When the
pinned provider's circuit trips, the session re-routes by policy immediately
and re-pins to whatever serves it. Keyless traffic is unaffected and keeps
rotating by policy.

### Traffic Visibility

A bounded ring of recent request records (metadata only: timestamp, endpoint,
route, provider, model, status, attempts, latency, TTFT, error, request id —
never bodies) is kept in memory (`server.request_log_capacity`, default 256):

- `oxllm status -vv` renders the most recent records; the header carries the daemon
  version and any failed reload or pending restart-required warning.
- `oxllm tail [-r N]` prints the last N records and then follows live traffic
  over a localhost-only SSE stream; plain lines, so `grep`/`jq` compose.
- Admin-offline providers show as "Offline (admin)" instead of looking healthy.

### Decision Endpoints (/v1/systemone)

llama.cpp decision models (typed choice/score questions answered in one
forward pass) route through the provider pool like chat. Point a virtual
model at decision-capable providers and POST to `/v1/systemone`:

```toml
[virtual_models]
route-decisions = [
  { provider = "llamacpp-local", model = "Kev-4B-Q4_K_M" },
  { provider = "hosted-jev",     model = "jev" },
]
```

```sh
curl -X POST http://127.0.0.1:8080/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{"model":"route-decisions","state":"router","questions":[...]}'
```

Model rewrite per target, circuit breaking, and failover all apply; the
response passes through verbatim.

### Status & Metrics

`oxllm status` answers "is anything wrong?" first, then lets you drill down:

| Command | Shows |
|---|---|
| `oxllm status` | health, a list of problems, one row per route (state, strategy, available/total entries, requests, failures, p50/p95) |
| `oxllm status -v` | + each route's entries: state (with retry countdown), API, priority/weight tier, traffic, TTFT |
| `oxllm status -vv` | + provider reachability, token and latency percentiles, the last 15 requests |
| `--route NAME` | narrows any level to one virtual model |
| `--json` | the same tiers as JSON for scripts, e.g. `oxllm status --json \| jq '.health.problems'` |

A route is **ok** (every entry available), **degraded** (some), or **down** (none can take a request). Entry states are `healthy`, `probing`, `rate_limited`, `open`, and `offline` (admin). Traffic is attributed per `(provider, model)`, so two routes sharing a provider do not show each other's counts, and `cached_tokens` (upstream prompt-cache reuse) is reported per route. Tables drop optional columns to fit the terminal (`$COLUMNS` or `--width`).

The same counters feed the OpenTelemetry spans and metrics (see Telemetry below).

### Example Configs

- `config.toml` — cloud providers across 2 tiers (smart + basic) plus a local Ollama fallback

---

## 📟 CLI Subcommands

```bash
# Run
oxllm serve -c config.toml           # foreground; -v debug, -vv trace
oxllm validate -c config.toml        # syntax, references, cycles; run before reload
oxllm install -c config.toml         # run as a login service (launchd / systemd)

# Observe
oxllm status                         # problems first, then one row per route
oxllm status -v                      # + each route's entries
oxllm status -vv --json              # everything, as JSON
oxllm status --host router.lan       # a remote daemon (OXLLM_HOST / OXLLM_PORT)
oxllm tail -r 20                     # last 20 requests, then follow live (Ctrl-C to stop)

# Operate
oxllm provider list                  # providers and their state
oxllm provider offline <name>        # take a provider out of rotation (manual hold)
oxllm provider online <name>         # put it back
oxllm provider reset <name>          # clear circuit, failures, rate limit
oxllm reload                         # apply config edits (validated first); or --pid <pid> for SIGHUP
oxllm stop                           # graceful stop (drains in-flight streams)
oxllm uninstall                      # remove the service
```

`oxllm reload` and `oxllm stop` exit non-zero when no daemon can be reached or the new config is invalid, so `edit && oxllm reload` chains fail loudly instead of silently doing nothing. Every command has `--help` with examples and a suggested next step.

### Example `oxllm status` output

A pool with one provider down and a rate-limited sibling (default level):

```
oxllm 0.1.24  up 3h 02m  412 requests  DEGRADED

  ! pool-docs              degraded      1 of 2 entries available
  ! claude-ext             down          aws/claude-sonnet-5-5 (open), retry in 41s

Routes
+───────────────+──────────+──────────+───────+─────+──────+────────+────────+
| Route         | State    | Strategy | Avail | Req | Fail | p50    | p95    |
+───────────────+──────────+──────────+───────+─────+──────+────────+────────+
| pool-docs     | degraded | priority |   1/2 | 118 |    2 |  912ms | 3410ms |
| pool-easy     | ok       | priority |   3/3 | 204 |    0 |  655ms | 1203ms |
+───────────────+──────────+──────────+───────+─────+──────+────────+────────+

More: oxllm status -v (targets per route)  |  -vv (providers, recent requests)  |  --route NAME  |  --json
```

`-v` adds, per route, which entry is where and why (the Tier column shows `p1`/`w3` for an explicit priority or weight):

```
pool-docs  (priority: configured order, first healthy wins; failover on error)
+───+────────────+───────────────────────+───────────+───────────+──────+─────+
| # | Provider   | Model                 | State     | API       | Tier | Req |
+───+────────────+───────────────────────+───────────+───────────+──────+─────+
| 1 | claude-ext | aws/claude-sonnet-5-5 | open 41s  | anthropic | -    |  96 |
| 2 | claude-int | aws/claude-sonnet-5-5 | healthy   | anthropic | -    |  22 |
+───+────────────+───────────────────────+───────────+───────────+──────+─────+
```

All admin endpoints (`/health`, `/status`, `/reload`, `/admin/*`) are restricted to localhost — external callers receive `403 Forbidden`.

---

## 📊 Telemetry

oxllm exports [OpenTelemetry](https://opentelemetry.io/) traces and metrics via
[OTLP/HTTP](https://opentelemetry.io/docs/specs/otlp/) JSON. Span attributes follow
the [OpenTelemetry GenAI semantic conventions](https://github.com/open-telemetry/semantic-conventions-genai)
([client inference](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/client-inference.md)).

### Collector options

Any OTLP/HTTP-compatible collector works: [Jaeger](https://www.jaegertracing.io/),
[Grafana Alloy](https://grafana.com/oss/alloy-opentelemetry-collector/), the
[OpenTelemetry Collector](https://opentelemetry.io/docs/collector/), or anything
else that accepts OTLP. Set `otel_endpoint` to its base URL and you're done.

For a simple local setup with no extra infrastructure, [**otelite**](https://github.com/planetf1/otelite)
is a lightweight single-binary collector and viewer that stores traces and metrics
locally (no Docker, no Prometheus, no Jaeger required):

```bash
# Install and start (listens on http://127.0.0.1:4318 by default)
brew install planetf1/tap/otelite
otelite serve &

# Example queries using otelite's CLI
otelite traces list --since 1h      # all recent traces
otelite traces list --status ERROR  # failed requests
otelite metrics list                # metric names and latest values
```

### Configuration

Set `otel_endpoint` in `[server]` to point at your OTLP HTTP collector:

```toml
[server]
otel_endpoint = "http://127.0.0.1:4318"
```

If the endpoint is unreachable or not configured, oxllm logs a warning and starts
degraded — telemetry events are silently discarded. The proxy always works
without a collector.

### Span Attributes (Traces)

Every request produces one `oxllm.transaction` span. Standard attributes follow the
[GenAI client inference conventions](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/client-inference.md);
`proxy.*` and `gen_ai.client.ttft_ms` are oxllm extensions.

| Attribute | Example | Notes |
|---|---|---|
| `gen_ai.operation.name` | `chat` / `messages` | Endpoint family |
| `gen_ai.provider.name` | `claude-ext` | Provider that served it (last tried on failure) |
| `gen_ai.request.model` | `aws/claude-sonnet-5-5` | Upstream model used |
| `gen_ai.usage.input_tokens` | `1420` | Total input tokens (Anthropic: includes cache reads and creations) |
| `gen_ai.usage.output_tokens` | `312` | Output tokens |
| `gen_ai.usage.cache_read.input_tokens` | `1100` | Tokens served from upstream prompt cache (Anthropic only; absent when 0) |
| `gen_ai.usage.cache_creation.input_tokens` | `280` | Tokens written to upstream prompt cache (Anthropic only; absent when 0) |
| `gen_ai.response.finish_reasons` | `stop` | Set to `stop` on success; absent on failure |
| `gen_ai.client.ttft_ms` | `320` | Time to first token (ms). Streaming: time to first headers. Non-streaming: total latency. Absent on failure. *(oxllm extension)* |
| `error.type` | `all_providers_failed` | Set on failure; value matches `proxy.initial_failure_reason` |
| `proxy.route` | `pool-docs` | Virtual model the client asked for |
| `proxy.attempts_required` | `2` | Pool entries tried |
| `proxy.initial_failure_reason` | `all_providers_failed` | Failure reason: `all_providers_failed`, `no_available_provider`, `stream_failed` |
| `proxy.request_id` | `oxllm-3dc0...` | Matches the `x-request-id` response header |

A request that fails after every entry (or whose stream breaks) gets span status `ERROR` and `error.type` set, so `otelite traces list --status ERROR` finds it immediately. Spans propagate an incoming W3C `traceparent` when present, linking upstream caller traces.

### Metrics

| Metric | Type | Tags | Description |
|---|---|---|---|
| `llm_proxy.provider.status` | Gauge | `provider.name` | `0` = healthy, `1` = rate-limited, `2` = circuit tripped |
| `llm_proxy.request.duration` | Histogram | `gen_ai.*` | Total request lifecycle (ms), buckets 5 ms – 10 min |
| `llm_proxy.ttft` | Histogram | `gen_ai.*` | Time to first token (ms), buckets 50 ms – 60 s |
| `llm_proxy.tokens.consumed` | Counter | `gen_ai.*` + `type` | Cumulative tokens; `type` is `input`, `output`, `cache_read`, or `cache_creation` |

Metrics are exported every 60 s by default. `otel_endpoint` is the collector's base URL; oxllm appends `/v1/traces` and `/v1/metrics` itself.

### Logging

Logs are emitted via `tracing` to stdout with `EnvFilter` support:

- **Default**: `info` — server start/stop, circuit transitions, errors
- **`-v`**: `debug` — adds per-request routing info
- **`-vv`**: `trace` — full request/response details

Override via `RUST_LOG` env var:
```bash
export RUST_LOG=oxllm=debug,oxllm_core=info
oxllm serve
```

## 📄 License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.
