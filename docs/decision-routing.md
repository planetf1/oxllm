# Decision routing (`policy = "decision"`)

Status: implemented (the `decision` routing policy). This document began as
the design and was revised through several independent reviews; treat it as a
design record: the `file:line` citations in the design sections point at the
tree as it was when they were written and will drift, so search for the
named function or constant instead. Behaviour added after the design
(per-format outcome coverage, `outcome_gaps`, `decision_stats`, judge
`temperature`, named multiple routers) is described in the sections it
touches. Deferred items are listed at the end; remaining open points in
[Open questions](#open-questions).

## Summary

A fourth routing policy beside `priority`, `fastest` and `cheapest`. A virtual
model with `policy = "decision"` does not pick among providers. It classifies
the request with a decision model (System One, `POST /v1/systemone`, which
oxllm already proxies with circuit breaking and failover) and re-routes the
request to another virtual model chosen by the answer. That target can use any
policy, so primary/backup per outcome needs no new mechanism: the judge is
reached through an ordinary virtual model pool, and each outcome is an
ordinary chain.

Clients with no router of their own (scripts, editors, one-shot tools) get
`model = "auto"` and a sensible tier choice. The judgement is made centrally;
a harness-side router with more context (branch identity, request kind,
in-band user overrides) still does better for interactive agent sessions, and
the two compose: such a harness names an outcome virtual model directly and
never enters the decision policy. Optional client hints that narrow the gap
are designed below but not built ([Header hints](#extension-header-hints-design-only)).

## Config

### Schema

A decision virtual model needs the policy entry, an empty `virtual_models`
entry so the name resolves like any other, and a `[decision.<name>]` table.

```toml
[policies]
auto = "decision"

[virtual_models]
# Judge pool: ordinary providers, ordinary failover. Dedicated to judging,
# so its route stats are judge stats.
judge = [
  { provider = "local-llama", model = "decision-model" },
  { provider = "backup-llama", model = "decision-model" },
]
# Outcome chains: any policy, any depth of `virtual` references.
easy     = [{ provider = "small-host", model = "granite-4.0-h-small" }]
standard = [{ provider = "mid-host",   model = "qwen3-coder" }]
complex  = [
  { provider = "big-host", model = "qwen3-coder-480b" },
  { provider = "mid-host", model = "qwen3-coder" },
]
# The decision virtual model has no targets of its own.
auto = []

[decision.auto]
judge      = "judge"     # virtual model that serves /v1/systemone
fallback   = "standard"  # the uncertainty bucket: used whenever the judge cannot decide
timeout_ms = 1500        # judge budget; exceeding it degrades
max_chars  = 8000        # classifier input cap (head + tail kept)
context_tags = ["context", "system-reminder", "memory"]  # stripped before judging
tie_break  = ["standard", "complex", "easy"]  # optional; default: fallback first, then criteria order
hysteresis_margin = 0.2  # challenger must beat incumbent by this (0 = off)
temperature  = 1.25      # optional judge sampling temperature (0..=2); absent sends no field

[decision.auto.outcomes]  # outcome name -> virtual model
easy     = "easy"
standard = "standard"
complex  = "complex"

[decision.auto.min_probability]  # optional per-outcome bars
complex = 0.5                    # a weak "complex" argmax goes to fallback

[decision.auto.question]
instructions = "Classify the software-engineering request in `prompt`."
[decision.auto.question.criteria]   # ORDER IS LOAD-BEARING
easy     = "Factual Q&A, lookups, trivial one-line edits, status checks"
standard = "Ordinary features, fixes, reviews, bounded refactors"
complex  = "Design decisions, cross-cutting changes, hard debugging, architecture"
```

Notes on shape:

- **Why a separate `[decision.<name>]` table.** `[policies]` is a flat
  `name -> enum` map (`config.rs:177-206`) and stays so: `decision` is a new
  `PolicyConfig` variant (`RoutingPolicy::Decision` in state). The per-policy
  payload sits beside it, keyed by the same name, so existing configs parse
  unchanged.
- **Why `auto = []`.** `resolve_route` keys off `virtual_models`
  (`state.rs:821-834`), so aliases and `server.default_model` can point at
  `auto` with no change (`default_model = "auto"` is the natural use, and is
  tested). The "has no targets" check (`config.rs:241-246`) is relaxed only for
  virtual models whose policy is `decision`; a decision virtual model *with*
  targets is rejected (they would never be used). A missing `auto = []` gets an
  actionable error: "add `auto = []` under `[virtual_models]`".
  The empty entry is not free: `/status` and `/v1/models` must special-case
  it (see [Status and model listing](#status-and-model-listing)).
- **Outcome names are the keys of `criteria`.** `outcomes` must have exactly
  those keys; `fallback`, `tie_break` and `min_probability` keys must be
  outcome names. The question type is fixed to `choice` (one winner); `type`
  is not configurable. `question` and `outcomes` are both required in v1; a
  built-in default question is deferred.
- **`temperature` (optional).** Sent as a top-level field on the judge
  request (llama.cpp and vLLM accept it on `/v1/systemone`). The judge's
  probability peakedness decides whether high `min_probability` bars are
  reachable at all; this tunes it per decision model without a provider-level
  sampling setting that would also affect chat traffic through that provider.
  Range 0..=2 inclusive; absent means no field is sent.
- **`fallback` is the uncertainty bucket by definition.** Every "can't decide"
  path lands there (judge failure, low confidence, tie). Pick the outcome that
  is safe to be wrong with, usually the middle tier.

### Key order (load-bearing)

Reordering a System One question's criteria changes the decision, which is why
the workspace builds `serde_json` with `preserve_order` (`Cargo.toml:20`, test
`test_body_rewrite_preserves_key_order`). The TOML side was checked by
experiment with the locked versions (toml 0.8.23, serde_json 1.0.154,
non-alphabetical input `standard, easy, complex`):

- TOML deserialised into `serde_json::Value`/`serde_json::Map`: document order
  **kept** (serde_json's `preserve_order` map).
- TOML into `toml::Value`: **sorted** alphabetically (toml is built without
  `preserve_order`).
- Into `HashMap`: unordered.

So `question` is a typed struct with `deny_unknown_fields`:

```rust
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DecisionQuestion {
    instructions: String,
    criteria: serde_json::Map<String, serde_json::Value>,
}
```

Verified against the locked versions: this keeps `criteria` in document order
(the `preserve_order` map carries it) *and* rejects a typo like `instruction =`
with `unknown field`, which a raw `serde_json::Map` would silently forward to
the judge. Validation additionally requires every `criteria` value to be a
non-empty string without `<` or `>` (they would corrupt the tag-stripping and
the wire). The struct is built once at state-build time and serialised into
each judge body from there. Never `toml::Value`, `HashMap` or `BTreeMap`.
Phase 2 starts with a test that parses a non-alphabetical criteria table from
TOML and asserts the serialised judge body keeps it.

### Validation (fail loud at load)

In `Config::validate`, beside the existing virtual-model reference check:

1. `policies.<n> = "decision"` requires `[decision.<n>]` and an empty
   `virtual_models.<n>`; `[decision.<n>]` requires the policy.
2. `judge`, every `outcomes` value and `fallback`'s target must be defined
   virtual models (aliases are not resolved here; the error says so).
3. `judge` must not be a decision virtual model and must not equal `n`. Its
   pool must contain at least one enabled provider with `api = "openai"`
   after flattening (the judge dispatches through `JUDGE_SPEC`, which is
   OpenAI-format like `SYSTEMONE_SPEC`).
4. Key sets as above; probabilities and `hysteresis_margin` in `[0,1]`;
   `temperature`, when set, in `[0,2]`; `timeout_ms` in `1..=10000`;
   `max_chars` in `1..=200000`; `context_tags` entries non-empty and free of
   `<`, `>` and whitespace.
5. `fallback`'s virtual model must not be a decision virtual model, so the
   degraded path never makes another judge call.
6. **Recursion.** Decision edges (`n -> every outcome target`) join the graph
   that `check_virtual_model_references` already walks (three-colour DFS with
   cycle report, `config.rs:384-436`). Direct self-reference
   (`outcomes.easy = "auto"`) is a one-node cycle and reports `auto -> auto`.
   Decision → decision chains (a `complex` outcome that sub-classifies) are
   allowed, acyclic, and capped at **`MAX_DECISION_DEPTH = 3` decision hops at
   config time**, much tighter than `MAX_VIRTUAL_MODEL_DEPTH = 16`
   (`config.rs:369`). The `judge` edge is not followed: it is a different
   request type, and rule 3 keeps decision nodes out of it.
7. A decision virtual model may not be the target of a `virtual = "…"`
   reference: it has no static targets to splice. New explicit rule, since
   today's check would accept it and flatten it to nothing.
8. Unknown keys in `[decision.*]` fail (`deny_unknown_fields`).

`flatten_virtual_models` is unchanged: an empty target list flattens to an
empty vec (`config.rs:460-478`).

## Request flow

The hook sits in `proxy_request` (`routes.rs`) immediately after `route_name`
is resolved (`routes.rs:838-859`) and before `resolve_candidates_for`
(`routes.rs:861`); that is the only slot where an empty `auto` works.
Everything downstream (affinity, breakers, failover, accounting) then sees an
ordinary virtual model, and the final record names the outcome chain that
served the request.

```
route = resolve_route(model)
hops = 0
while policy(route) == Decision:          # validated to <= 3 hops
    route, record = decide(route)         # may call the judge
    hops += 1
    if hops == MAX_DECISION_DEPTH and policy(route) == Decision:
        # defensive only; validation prevents it. Route to the fallback of
        # the decision model about to be entered, and leave the usual trail
        # (counter, RecordDecision, a record with reason `depth_cap`).
        route = fallback_of(route)
... existing candidate resolution, ordering, failover on `route` ...
```

### `decide(route)`

1. **Endpoint gate.** Only `chat/completions` and `messages` (the endpoints
   with a `messages` array). `/v1/messages/count_tokens` (Anthropic clients
   call it with the same `model`) is sticky-only: incumbent if one exists,
   else `fallback`, never judged — the client must count against the model
   that would serve its session, not the fallback. Others go to `fallback`
   with reason `unsupported_endpoint`, no judge call.
2. **Strip context first.** Every text span used below has `context_tags`
   blocks removed (see [Classifier input](#classifier-input)).
3. **Request kind from wire shape** (`classify_kind`):
   - Find the *last genuine user message*: role `user`, with non-empty text
     after stripping, and not made only of `tool_result` blocks. OpenAI
     `system`/`developer` messages never count as user text. String and array
     `content` are both handled (text parts concatenated).
   - `continuation` if **any** `tool_result` block, or **any** `role: tool`
     message, appears after that message, or in it. A `<system-reminder>` text
     block appended beside tool results therefore does not make a new turn,
     and neither does a `user` message a client injects after tool messages.
   - `continuation` also when the last message is `assistant` (prefill).
   - `new_turn` when the last genuine user message is the last message.
   - `no_input` when there is no genuine user message at all (system-only,
     empty `messages`, image-only turn).
4. **Memory key** (see [Session memory](#session-memory)): decision name +
   session key (when present) + conversation fingerprint.
5. **Choose:**
   - `new_turn` → classify, then [selection](#selection) with the incumbent
     (if any) for hysteresis. Judge failed → keep the incumbent when there is
     one (reason `judge_failed_held`), else `fallback`.
   - `continuation` with an incumbent → reuse it, no judge call (`sticky`).
   - `continuation` without one → classify the last genuine user text once
     and store it (`recovered`). This covers assistant prefill on a first
     request too.
   - `no_input` → incumbent if any (`sticky`), else `fallback` (`no_input`).
6. **Store** the outcome against the memory key, with its probability vector.
   A degraded result with no incumbent to hold is stored as `degraded` (no
   vector), so tool steps after a dead judge do not retry it; the next new
   turn tries again. Concurrent requests on one key: last writer wins.
7. Resolve the outcome through `outcomes` and return the target with the
   decision record.

Explicit overrides need no code: a client that names an outcome virtual model
(`model = "complex"`) never enters the policy.

**Known wire-shape limits** (no client cooperation can fix these):

- A compaction or summary request ("summarise this conversation") looks like a
  new turn and will be judged. Harmless for routing (it costs a judge call),
  and compaction rewrites history, so the fingerprint changes anyway and the
  next turn classifies fresh, which is the right moment to switch: the prompt
  cache is already dead.
- Side requests (title generation and the like) share the session key. The
  fingerprint keeps them from overwriting the main conversation's incumbent
  when their system prompt or first message differs; when both are identical
  they collide. Documented, not solved.

### Classifier input

- Text of the last genuine user message (images are not sent).
- `context_tags` blocks (`<context …>…</context>`, `<system-reminder>`,
  `<memory>`) are removed by a small non-regex scanner: case-sensitive tag
  names, attributes allowed, nesting handled. **Matched pairs only:** an
  unterminated opener (a lone `<context>`, or `#include <memory>` in a
  question about C++) is left as text — harness-injected blocks are always
  closed, so nothing real is lost, while stripping to the end would truncate
  genuine questions. If a message's text consists only of matched
  context-tag blocks, it is not a genuine user message (step 3).
- Capped at `max_chars`, keeping head and tail with an elision marker in the
  middle (instructions often sit after a long paste). This bounds the judge
  body regardless of `max_body_bytes`.

### The judge call

Body, confirmed against a live System One endpoint (llama.cpp-style
`/v1/systemone`, a public Granite decision model, about 180 ms warm):

```json
{"model": "<judge vm>", "state": {"prompt": "<text>"},
 "questions": {"tier": {"type": "choice", "instructions": "...", "criteria": {"easy": "...", "standard": "...", "complex": "..."}}}}
```

Answer: `answers.tier.{type: "choice", choice, probabilities: {..}, confidence}`.
The array-shaped bodies in oxllm's existing systemone tests are pass-through
fixtures, not the protocol.

- The question object is cloned from the pre-built ordered map; the body is
  serialised with `serde_json::to_vec`. No path re-sorts it.
- **Dispatch by re-entering `proxy_request`** with `JUDGE_SPEC` (the
  systemone endpoint plus error-body redaction): it takes
  owned `Bytes` and returns an axum `Response` (`routes.rs:779-786`), the
  non-streaming success path returns a buffered body, and reading it back with
  `axum::body::to_bytes` is cheap. This reuses model rewrite, breakers,
  failover, request log and telemetry. `Box::pin` breaks the async recursion.
  The judge request gets an empty `HeaderMap`: no client auth, session key or
  traceparent is forwarded, and the `/v1/*` auth middleware is not in the path
  because the call is direct. Its `request_id` is `<outer id>.judge`.
- **Run it in a spawned task; time out the wait, never the task.** Dropping a
  `proxy_request` future mid-attempt leaks a HalfOpen probe permit: the permit
  lives in a local (`held`, `routes.rs:1007`) and is released only by the
  feedback paths (`router.rs:335-400`); a stuck permit makes `admit` return
  `Skip` forever in HalfOpen (`router.rs:196-202`), idle decay only revives
  `Open`, and reload carries the permit across (`main.rs:706`). Request
  counters also skew. So `decide` does
  `tokio::spawn(judge)` and `tokio::time::timeout(timeout_ms, handle)`: on
  timeout the request proceeds on the degraded path while the task finishes
  normally and runs its breaker feedback. The task is bounded by the judge
  providers' own upstream timeouts. A client disconnect drops only the outer
  handler, not the spawned judge. A panicked judge task surfaces as
  `Err(JoinError)` and degrades like any judge failure (`judge_failed`).
  The spawned future goes through a small helper returning
  `Pin<Box<dyn Future<Output = Response> + Send + 'static>>` so the recursive
  future needs no auto-trait proof (the spec consts are `'static`).
- **Pre-existing bug, fixed first:** the same permit leak happened whenever a
  client disconnected mid-attempt and axum dropped the handler future. A
  `ProbeGuard` drop guard fixes it on its own branch
  (`fix/probe-permit-drop-guard`), ahead of this work; the spawned judge no
  longer depends on it either way.
- **Hung and slow judges.** `first_byte_timeout_secs` never applies to the
  judge (it is streaming-gated and `SYSTEMONE_SPEC.streaming` is false), so
  the real bound on a hung judge is the judge provider's reqwest
  `upstream_timeout_secs` (default 5 s; minutes when the provider entry is
  shared with slow chat models). Until it fires, every new turn waits its
  full `timeout_ms` and spawns another judge task. Two mitigations: a
  load-time **warning** when a judge pool provider's effective upstream
  timeout is more than 4x `timeout_ms` (with the fix: use a dedicated
  provider entry, same `base_url`, short `upstream_timeout_secs`), and a
  per-decision `Semaphore::try_acquire` capping in-flight judge tasks
  (degrade with reason `judge_busy`) so a hang cannot pile tasks up at the
  new-turn rate. `judge_busy` counts toward the consecutive-failure guard:
  a burst over 64 in-flight judges therefore raises the `/status` problem
  even while the judge is healthy, which is the intended trade (a queue is
  also a broken decision path). A judge that is slow but answering (past `timeout_ms`, under
  its upstream timeout) returns `Success` to the breaker forever, so its
  circuit never opens and every judged turn degrades: the consecutive-failure
  degradation counter is the signal that catches it, and it is deliberate
  that the breaker does not.
- **Dead judge cost.** When every judge provider's circuit is open,
  `proxy_request` returns at once, so a dead judge does not cost each new turn
  the full `timeout_ms`; only a hung, not-yet-tripped judge does (see above).
- **Judge 4xx and the breaker.** For OpenAI-format, non-stateful endpoints a
  4xx is a `ModelError` and counts against the provider's circuit
  (`routes.rs:1358-1360` passes 4xx through only for Anthropic or stateful
  specs). Accepted: the judge body is bounded and generated by oxllm, so a 4xx
  means misconfiguration (wrong model name, endpoint that does not speak
  System One), and opening the judge circuit is the right reaction. The
  operator sees it through the loud signal below.
- **Parse.** Missing answer, non-`choice` type, `choice` not an outcome,
  missing or non-numeric `probabilities`, non-2xx or non-JSON → `bad_answer`.
  `confidence` is recorded but not used in v1.

### Selection

A pure function, unit-tested without I/O:

```
choose(probs, cfg, incumbent: Option<&Incumbent>) -> Choice { outcome, raw_outcome, reason }
```

1. `raw_outcome` = argmax over the configured outcomes. Exact ties resolve by
   `tie_break` order among the tied outcomes only (default: `fallback` first,
   then criteria order).
2. **Bar.** If `raw_outcome` has a `min_probability` and its probability is
   below it, the outcome is `fallback`, reason `low_confidence`. When
   `raw_outcome` is already `fallback` the bar is a no-op (not counted).
3. **Hysteresis (v1, simple).** With a non-degraded incumbent whose outcome
   differs from the result and `hysteresis_margin > 0`: switch only if
   `probs[result] - probs[incumbent] >= margin`, both read from the *current*
   vector; otherwise hold, reason `held`. Every switch moves the session to a
   different chain and discards the upstream prompt cache, which dominates
   agent-session cost, so the default is on (0.2). A degraded incumbent counts
   as no incumbent.
4. **Stretch, hook only.** A margin that grows with prompt size (estimated
   from body length, bytes/4, needing no client header) and a zero margin
   right after a detected compaction. `choose` already takes the incumbent; it
   gains an `estimated_tokens` argument. Config slot reserved
   (`[decision.<n>.hysteresis]`, rejected as "not yet supported" if present).

## Session memory

`DecisionMemory` stores
`key -> (outcome, probabilities | degraded, last_seen)`.

- **Key** = decision name + session key (when present) + conversation
  fingerprint. The session key is the existing `session_key()` helper
  (`routes.rs:584-608`): the configurable `session_affinity_header` (default
  `x-session-id`), then the body's `prompt_cache_key`, then Anthropic
  `metadata.user_id`. The fingerprint is a 64-bit hash of the conversation's
  opening text and the first user message text (both raw, unstripped): the
  opening text is the first `system` or `developer` message in an OpenAI
  `messages` array, or the top-level Anthropic `system` field (a string or a
  content-block array, whose text parts are concatenated). It is stable
  across a linear conversation and changes on compaction.
- **Keyless clients get stickiness too.** Without a session key the
  fingerprint alone is the key. Scripts and editors (the target audience) often
  send no key; without this, a keyless agent loop's tool steps would split
  from the judged turn start onto `fallback`. Two keyless clients with an
  identical system prompt and first message share an incumbent; acceptable
  for a routing hint.
- **Structure.** `HashMap<u64, Entry>` behind a std `Mutex` (key hashed once,
  no `String` allocation per lookup), with a recency stamp; eviction of stale
  and least-recent entries happens on insert when over capacity, not on every
  lookup. Capacity 4096, TTL 1 hour. Held for O(1) work per request, never
  across `.await`. The `CLAUDE.md` lock-free rule concerns the breaker's
  `probe_in_flight` permit, which this never touches.
- **Provider affinity** is unchanged and orthogonal: after the outcome chain is
  chosen, `ordered_candidates` pins the session to a provider within it.
- **Reload.** `build_app_state(config, Some(&previous))` carries
  `session_affinity`, route stats, the request log and provider health across
  SIGHUP (`main.rs:706-716, 775-815`). `DecisionMemory` is carried the same way,
  so a reload does not force every live session to re-classify and pay a
  cache switch. Entries whose outcome no longer exists in the new config are
  ignored on lookup. `DecisionRuntime` itself is rebuilt from config on every
  reload, so its in-process counters and the consecutive-failure count reset
  (a dead judge loses its `/status` problem until five more failures), and
  the judge semaphore is fresh, so in-flight judges can briefly reach twice
  the cap across a reload. The OTel counters are unaffected.

## Failure modes

Invariant: **a judge failure never fails the user request.** The user
request can still fail for the reasons any request can (the chosen chain, or
the fallback chain, exhausted), but never *because of the judge*.

- **Judge pool down, circuits open, all providers failed:** `judge_failed`;
  hold the incumbent if any, else `fallback`.
- **Timeout:** `judge_timeout`; same. The judge task keeps running to
  completion so breaker state stays correct.
- **Unusable answer:** `bad_answer`; same.
- **Low confidence:** `low_confidence` (a decision, not a judge failure;
  counted separately).
- **No input / unsupported endpoint:** `no_input`, `unsupported_endpoint`.
- **Client disconnect during the judge:** the spawned judge task completes; the
  user request is gone; nothing leaks.
- **Wrong wire format** (an OpenAI client whose decision selects an
  Anthropic-only outcome chain, or the mirror): the request degrades to the
  fallback outcome with reason `outcome_unavailable`, visible in the record,
  `oxllm tail` and the counters; the session incumbent is kept, because the
  tier is right and only this endpoint cannot serve it. When the fallback
  also lacks the format, the request fails with a 400 naming both outcomes
  and the format, and leaves a record. Load time warns (never rejects: a
  router may legitimately serve one client format), and `/status` shows the
  gaps on the decision route as `outcome_gaps` (e.g. `complex: no anthropic
  provider`).
- **Outcome chain exhausted** (every provider in the chosen chain down):
  that chain's existing 502. No spill to `fallback` in v1 (open question 2).
- **Latency tax:** a judged new turn waits up to `timeout_ms` before the real
  call starts; for streaming this lands in time-to-first-token. Warm judges
  answer in roughly 100–200 ms; a cold model load (1–2 s) can exceed the
  default and degrade the first turn after idle, which is acceptable.
  Continuations pay nothing.
- **Silent degradation guard.** A misconfigured judge would otherwise route
  everything to `fallback` while looking healthy. Per decision model, an
  `AtomicU32` counts consecutive degraded judge attempts (reset on success);
  at 5 or more, `/status` adds a problem on the route (scope `route`, kind
  `degraded`, detail `decision judge failed N consecutive times; every
  request is degraded to the fallback outcome`) and health reads
  `degraded`. Only judge attempts move the counter (sticky and other
  non-judge reasons leave it alone). Lock-free, no window bookkeeping.

## Multiple decision models

Any number of named decision routers can coexist: one `[decision.<name>]`
table per model, each with its own question, outcome set, judge pool, bars
and stickiness. `AppState.decisions` is keyed by name, the session memory
key includes the name, and validation checks every table independently (a
bad second table is rejected while the first is fine). `auto` is only the
conventional name for the general-purpose router; `docs` below is a second
one that routes prose-versus-code work with a different question and its
own chains.

```toml
[policies]
auto = "decision"
docs = "decision"

[virtual_models]
judge     = [{ provider = "local-llama", model = "decision-model" }]
easy      = [{ provider = "small-host", model = "granite-4.0-h-small" }]
standard  = [{ provider = "mid-host",   model = "qwen3-coder" }]
complex   = [{ provider = "big-host",   model = "qwen3-coder-480b" }]
prose     = [{ provider = "mid-host",   model = "qwen3-coder" }]
code      = [{ provider = "mid-host",   model = "qwen3-coder" }]
auto      = []
docs      = []

[decision.auto]
judge      = "judge"
fallback   = "standard"
[decision.auto.outcomes]
easy     = "easy"
standard = "standard"
complex  = "complex"
[decision.auto.question]
instructions = "Classify the software-engineering request in `prompt`."
[decision.auto.question.criteria]
easy     = "Factual Q&A, lookups, trivial one-line edits"
standard = "Ordinary features, fixes, reviews, bounded refactors"
complex  = "Design decisions, cross-cutting changes, hard debugging"

[decision.docs]
judge      = "judge"
fallback   = "code"
[decision.docs.outcomes]
prose = "prose"
code  = "code"
[decision.docs.question]
instructions = "Is the request in `prompt` primarily prose writing or code work?"
[decision.docs.question.criteria]
prose = "Documentation, reports, READMEs, user-facing writing"
code  = "Coding, debugging, testing, refactoring"

# Client-facing wiring: a client built for GPT names gets the general
# router; a plugin that knows about the docs router names it directly.
[aliases]
gpt-4o = "auto"
```

Each model's session memory is isolated by name, so one conversation can
use both (the same `x-session-id` through `auto` and `docs` keeps two
independent incumbents). Clients reach a router by its virtual model name,
through `[aliases]`, or via `server.default_model`.

## Status and model listing

An empty `auto = []` would otherwise read as broken: `RouteSummary` computes
`0 of 0 available` → state `down` (`routes.rs:405-413`), the problems list
reports the route down (`routes.rs:441-450`), overall health becomes `down`
(`routes.rs:497-501`), and `/v1/models` hides it because it needs a healthy
target (`routes.rs:68-105`). So decision virtual models are special-cased:

- `policy` reports `"decision"`.
- Availability is that of the **fallback chain** (the one chain the policy can
  always reach): `ok` / `degraded` / `down` mirror it. `targets` and
  `available` count that fallback chain's entries, so the fraction stays
  meaningful.
- `/v1/models` lists the decision model when its fallback chain is healthy.
- The degradation guard above adds its own problem line.

## Telemetry

Existing machinery only.

1. **`RequestRecord`** (ring behind `/status` and `oxllm tail`) gains
   `decision: Option<DecisionRecord>` with `skip_serializing_if = "Option::is_none"`.
   `RequestRecord` is serialise-only and `tail`/`status` read fields by name
   with defaults (`main.rs:1924-1939, 2465-2475`), so existing consumers are
   unaffected. Fields: `name`, `outcome`, `raw_outcome`, `reason`,
   `probability` (of `outcome`), `judge_ms`. `reason` is one of `judged |
   held | sticky | recovered | low_confidence | judge_failed |
   judge_failed_held | judge_timeout | judge_busy | bad_answer | no_input |
   unsupported_endpoint | depth_cap | outcome_unavailable` (+ `forced` with
   header hints). `route` stays the outcome chain that served the request.
   `oxllm tail` shows `auto->complex (judged)` beside the route; the
   probability is in the record, not the tail line.
2. **Judge rows.** The judge call's own record has endpoint `systemone`, route =
   the judge virtual model, `request_id` `<outer>.judge`. A terminally failed
   judge attempt writes the upstream's parsed `error.message` or raw body
   into the terminal record's `error` field (`routes.rs:1538-1545`,
   `last_upstream_error`), which can echo the prompt. The judge therefore
   dispatches through a dedicated `JUDGE_SPEC` (same path and format as
   `SYSTEMONE_SPEC`) carrying a new `redact_upstream_errors: bool` flag on
   `EndpointSpec`: when set, the terminal record's `error` holds the status
   code and a fixed reason string instead of the upstream body. A dedicated
   judge virtual model keeps judge traffic out of any user-facing systemone
   route's stats.
3. **Counters** per decision model: per-outcome `AtomicU64`s fixed at
   state-build from the config (no allocation or locking on the hot path),
   per-reason counters, the consecutive-failure counter, and a
   `judge_latency` `Histogram` (the existing type). They are surfaced in
   `/status` on the decision route as `decision_stats`
   (`outcomes`, `reasons` with zero-count reasons omitted, `judge_count`,
   `judge_mean_ms`, `judge_p50_ms`, `judge_p95_ms`), next to `outcome_gaps`,
   so operators do not need an OTel backend to see them. Counts live in
   the runtime and reset when the config reloads; the OTel counters below do
   not. The `oxllm status` text view does not render `decision_stats` yet
   (JSON only). **Resolution:** `judge_mean_ms` is exact, but `judge_p50_ms`
   and `judge_p95_ms` (like the route `latency_p*_ms` fields) are nearest-rank
   percentiles reported as the *upper bound of the histogram bucket* the
   ranked sample fell in. Buckets step by about 1.6x (1, 2, 3, 5, 8, 13 ...
   987, 1597 ms ...), so a 100 ms judge reads as 144; treat them as "at
   most", not as exact milliseconds. A follow-up could add interpolation or
   finer buckets if sub-bucket precision is ever needed.
4. **OTel.** One new `TelemetryEvent::RecordDecision { name, outcome, reason,
   judge_duration, request_id, trace_id, parent_span_id }`; the worker adds a
   counter `llm_proxy.decision.outcomes` (attributes `decision`, `outcome`,
   `reason`, all config-bounded) and a histogram
   `llm_proxy.decision.judge.duration`, following the existing `llm_proxy.*`
   names. The judge's HTTP round trip is already an ordinary
   `RecordTransaction` (operation `systemone`).
5. **No prompt text** in logs, records or telemetry: the `debug` log line
   holds the probability vector (raw `f64`s, not rounded), and the
   `bad_answer` path logs nothing of the judge body (it maps straight to the
   reason).

## Recursion guard (summary)

- **Config time:** cycles (including `auto -> auto`) rejected with their path;
  decision hops capped at 3; judge and fallback may not be decision models;
  decision models may not be `virtual =` targets.
- **Request time:** a loop, not recursion, with the same cap as a defensive
  backstop (`depth_cap`, routes to the fallback of the decision model about
  to be entered, and records it like any other reason).
- The judge call re-enters `proxy_request` with `JUDGE_SPEC`. The decision
  hook runs for every request, so what prevents recursion is validation:
  the judge must not be a decision model, so the judge's own request never
  enters a decision hop.

## Phase 2 plan and tests

Ordered so each step is verified before the next (unit tests unless noted; no
network):

1. Key order: TOML criteria in non-alphabetical order survive parse and judge
   body serialisation.
2. Config: example round-trips; each validation rule has a rejecting case
   (self-reference, three-node cycle, four decision hops, judge without an
   openai provider, `virtual = "auto"`, decision model with targets, missing
   `auto = []`); `default_model = "auto"` and an alias to `auto` accepted.
3. `classify_kind`: OpenAI and Anthropic shapes, parallel tool results, text
   block beside `tool_result`, user message injected after tool messages,
   assistant prefill, system-only, image-only, string vs array content.
4. Context stripping: wrapped, attributed, nested, all-context, plus an
   unterminated opener left as text (`#include <memory>`, a lone `<context>`).
5. `choose`: argmax, ties among a subset, bar below/above, bar on fallback is
   a no-op, hysteresis hold and switch, degraded incumbent ignored.
6. `DecisionMemory`: TTL, capacity eviction, key separation by decision name,
   session key and fingerprint; carried across a reload.
7. Flow with stub judges (the existing stub-upstream harness): judge up; 500;
   hangs past `timeout_ms` (assert the user is served by `fallback` *and* the
   judge provider's probe permit is released afterwards); bad answer;
   continuation reuses the incumbent with zero judge calls (stub call
   counter); keyless continuation sticky via fingerprint; record fields.
8. Status: a decision model reports its fallback chain's state; gateway
   health is `ok` with a healthy fallback; listed in `/v1/models`; the
   degradation problem appears after 5 consecutive failures.
9. Live smoke test against a local System One endpoint: manual, not in
   `cargo test`.

## Extension: header hints (design only)

A companion harness plugin may send simple context headers. Nothing is parsed
in v1; the hook points add code, not structure:

- **Request kind.** `classify_kind(payload)` becomes
  `classify_kind(headers, payload)`: a valid header value (`new_turn`,
  `continuation`, `cache_warm`, `compaction`) wins over wire inference;
  unknown values fall through. `cache_warm` → reuse the incumbent, never judge
  (a warm-up must hit the same upstream as the real request). `compaction` →
  do not judge the summary request itself, and let the *next* new turn
  classify with hysteresis off, since the cache is dead anyway.
- **Forced outcome.** Read before step 5 of `decide`; a configured outcome name
  skips the judge, reason `forced`; unknown names are ignored. This lets any
  client pick an expensive tier, which it can already do by naming the outcome
  virtual model, so it adds no new privilege; it still sits behind the
  existing API-key auth.
- **Estimated tokens.** Overrides the bytes/4 estimate feeding the hysteresis
  margin and, later, context-window fit.
- **Header names** follow the existing `x-` convention and are configurable
  like `session_affinity_header`; the exact set is agreed with the plugin side
  before anyone implements it.

## Known limitations (measured on a two-tier local setup)

These were found by running the policy against a real mixed-format pool set,
not by reading the code:

- **An outcome must be reachable in the client's wire format.** oxllm does
  not translate between OpenAI and Anthropic formats, and one decision model
  may serve both endpoints, so an outcome whose pool has no provider for the
  requesting client's format cannot serve that request. Observed on a mixed
  set (openai-format easy and standard pools, anthropic-format complex and
  docs pools): both directions. Handled since: the request degrades to the
  fallback with reason `outcome_unavailable` and a record, load time warns,
  and `/status` lists the gap as `outcome_gaps` (see
  [Failure modes](#failure-modes)). What remains is a design consequence, not
  a bug: a router that mixes formats silently serves only the fallback tier to
  one of the two client families, so prefer pools of one format per router.
- **Chained routers work for outcomes, not for the fallback.** A non-fallback
  outcome may point at another decision model (the inner router runs its own
  judge and its own coverage check), up to three decision models deep.
  How a nested outcome is checked and reported: at request time the outer
  hop skips its per-format coverage check for a decision target, because the
  inner hop checks its own outcomes and fallback, so a request whose inner
  router cannot serve its format falls to the *inner* fallback and fails
  with the inner router's 400 when that fallback lacks the format too, even
  if the outer fallback could have served it. At load time and in `/status`
  the check recurses into the inner router and names it
  (`complex -> inner docs (prose): no anthropic provider`); the load warning
  says the request degrades to the inner router's fallback. The request
  record and `oxllm tail` show only the first hop's decision, so an inner
  hop's `judge_timeout` or `outcome_unavailable` appears in the inner
  route's `decision_stats` and in OTel, not on the request line. The
  fallback cannot be a decision model, so chaining routers cannot
  express "tier first, then a docs check on the standard tier" when
  `standard` is also the fallback. The single-hop alternative is one flat
  question (for example easy/standard/complex/docs), which loses a
  "docs only above a minimum tier" rule: on a sample of eight prompts the flat
  question matched a tier-plus-docs pipeline on six and sent a trivial README
  edit to the docs pool where the pipeline kept it on the cheap tier.
- **The judge payload is `prompt` only.** A harness-side router can also pass
  the previous user message and the incumbent tier; here the judge answers
  cold, so numbers calibrated with those fields do not apply.

## Deliberately deferred

- Size-scaled hysteresis and compaction detection (hook and reserved config
  only).
- Header hints (above).
- Batching several judge questions per call (workload, sensitivity, docs or
  vision routes, budget ceilings). The body builder and parser take a map of
  named questions, so extra questions slot in without a protocol change.
- Using `confidence`; a built-in default question.
- Spill from an exhausted outcome chain to the fallback chain.
- Forwarding traceparent to the judge; caching judge answers by stripped text.
- `/v1/responses` and `/v1/completions` (no `messages` array to classify).
- Trust gating of sensitive content to trusted chains, budget ceilings:
  later iterations, one issue each.

## Open questions

1. **Probe-permit drop guard** (the pre-existing client-disconnect leak):
   resolved — fixed first on `fix/probe-permit-drop-guard`, with its own
   regression test and draft PR.
2. **Spill on an exhausted outcome chain.** Resolved: no spill in v1; the
   chain fails as the existing chain-exhaustion path does, and operators who
   want a soft floor list the fallback chain last in the outcome chain with a
   `virtual = "…"` reference — explicit and visible in config.
3. **Default `context_tags`.** Resolved: keep `context`, `system-reminder`
   and `memory`, conditional on matched-pair stripping (an unterminated
   opener stays as text, so `#include <memory>` in a genuine question is
   safe).
4. **Hysteresis default 0.2.** Resolved: ship on at 0.2, with `raw_outcome`
   and a `held` counter so the held rate is measurable from day one.
