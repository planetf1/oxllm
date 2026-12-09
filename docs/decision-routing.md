# Decision routing (`policy = "decision"`)

Status: design, phase 1. Nothing here is implemented. Reviewer questions are
collected in [Open questions](#open-questions).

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
`model = "auto"` and a sensible tier choice. This is the gateway half of the
"judge centrally, execute locally" split in pi-smart-router's
`docs/smart-proxy-design.md`. It is the ~80% solution: branch identity, request
kind and in-band user overrides stay harness-only (see
[Header hints](#extension-header-hints-design-only)).

## Config

### Schema

A decision virtual model needs three things: the policy entry, a (possibly
empty) `virtual_models` entry so the name resolves like any other, and a
`[decision.<name>]` table.

```toml
[policies]
auto = "decision"

[virtual_models]
# Judge pool: ordinary providers, ordinary failover. Must not be a decision
# virtual model.
judge = [
  { provider = "local-llama", model = "decision-model" },
  { provider = "backup-llama", model = "decision-model" },
]
# Outcome chains: any policy, any depth of `virtual` references.
easy     = [{ provider = "small-host", model = "granite-4.0-h-small" }]
standard = [{ provider = "mid-host",   model = "qwen3-coder" }]
complex  = [
  { provider = "big-host",   model = "qwen3-coder-480b" },
  { provider = "mid-host",   model = "qwen3-coder" },
]
# The decision virtual model itself has no targets of its own.
auto = []

[decision.auto]
judge    = "judge"       # virtual model that serves /v1/systemone
fallback = "standard"    # outcome used whenever the judge cannot answer
timeout_ms = 1500        # judge budget; exceeding it degrades
min_probability = 0.0    # winner below this => fallback (0 = off)
max_chars = 8000         # classifier input cap (head + tail kept)
context_tags = ["context", "system-reminder", "memory"]  # stripped before judging

[decision.auto.outcomes]  # outcome name -> virtual model
easy     = "easy"
standard = "standard"
complex  = "complex"

[decision.auto.outcome_min_probability]   # optional per-outcome bars
complex = 0.5            # weak "complex" argmax degrades to fallback

[decision.auto.question]
instructions = "Classify the software-engineering request in `prompt`."
[decision.auto.question.criteria]       # ORDER IS LOAD-BEARING
easy     = "Factual Q&A, lookups, trivial one-line edits, status checks"
standard = "Ordinary features, fixes, reviews, bounded refactors"
complex  = "Design decisions, cross-cutting changes, hard debugging, architecture"
```

Notes on shape:

- **Why a separate `[decision.<name>]` table.** `[policies]` is a flat
  `name -> enum` map and stays so (`decision` is a new `PolicyConfig` variant,
  `RoutingPolicy::Decision` in state). The per-policy payload lives next to it,
  keyed by the same virtual model name, so existing configs parse unchanged.
- **Why `auto = []`.** `resolve_route` and `/v1/models` key off
  `virtual_models`. The existing "has no targets" check is relaxed for
  virtual models whose policy is `decision`; every other virtual model keeps
  it. A decision virtual model with targets is rejected (they would never be
  used, so they are a config mistake).
- **Outcome names are the keys of `criteria`.** The `outcomes` map must have
  exactly those keys, and `fallback` must be one of them. The question type is
  fixed to `choice` (a decision policy needs one winner); the user cannot set
  `type`.
- **Defaults.** `timeout_ms = 1500`, `min_probability = 0`, `max_chars = 8000`,
  `context_tags` as above. `question` is optional: omitted, it defaults to the
  easy/standard/complex question measured in pi-smart-router
  (`docs/classifier-eval.md`), and `outcomes` may then be omitted too only when
  the outcome names equal the target virtual model names. Explicit is
  preferred; the first implementation requires `outcomes`.
- **Ordering when parsing the question (load-bearing).** `toml = "0.8"` is
  currently built without `preserve_order`; whether a `toml::Value` table or a
  `serde_json::Map` filled from the TOML deserializer keeps document order has
  to be proved, not assumed. Phase 2 starts with a failing test: parse the
  example above and assert the serialised `criteria` is `easy, standard,
  complex`, then also `complex, easy, standard` (a non-alphabetical order). If
  the `toml` path cannot do it, either enable `toml/preserve_order` or store
  criteria as an ordered array of `{ name, description }` pairs (the fallback
  schema). Either way the in-memory form is a `serde_json::Value` built once
  at state-build time and never rebuilt through a `BTreeMap`.

### Validation (fail loud at load)

All in `Config::validate`, beside the existing virtual-model reference check:

1. `policies.<n> = "decision"` requires `[decision.<n>]`, and
   `[decision.<n>]` requires the policy; `n` must be in `virtual_models`.
2. `judge`, every `outcomes` value, and `fallback` must be defined virtual
   models.
3. `judge` must not be a decision virtual model, and must not equal `n`.
4. `outcomes` keys equal `question.criteria` keys; `fallback` is an outcome
   name; `outcome_min_probability` keys are outcome names, values in `[0,1]`;
   `min_probability` in `[0,1]`; `timeout_ms` in `1..=60000`; `max_chars >= 1`.
5. `fallback`'s virtual model must *not* be a decision virtual model. This
   guarantees the degraded path always terminates without another judge call.
6. **Recursion.** The decision edges (`n -> outcome targets`, `n -> fallback`)
   are added to the graph that `check_virtual_model_references` already walks
   (three-colour DFS, cycle report, `MAX_VIRTUAL_MODEL_DEPTH`). Direct
   self-reference (`outcomes.easy = "auto"`) is a one-node cycle and reports
   `auto -> auto`. Decision -> decision chains are allowed (a `complex` outcome
   may itself be a decision virtual model that sub-classifies) as long as they
   are acyclic and within the depth cap. The `judge` edge is *not* followed
   (it is a different request type), but rule 3 keeps it out of the graph's
   decision nodes.
7. `[decision.*]` with unknown keys fails (`deny_unknown_fields`), like a typo
   should.

`flatten_virtual_models` is unchanged: decision virtual models flatten to
nothing, and `virtual = "auto"` references from another virtual model are
rejected (a decision virtual model cannot be spliced as a static group;
validation reports it).

## Request flow

The hook sits in `proxy_request` (`crates/oxllm/src/routes.rs`) immediately
after `route_name` is resolved and before `resolve_candidates_for`. Everything
downstream (affinity, circuit breaking, failover, accounting) then sees an
ordinary virtual model, so the final route record names the outcome chain that
served the request.

```
route = resolve_route(model)
depth = 0
while policy(route) == Decision and depth < MAX_DECISION_DEPTH:   # 3
    route, info = decide(route)        # may call the judge
    depth += 1
if policy(route) == Decision:          # cap hit, only possible after a reload
    route = decision_cfg(route).fallback   # a non-decision VM (rule 5)
... existing candidate resolution, ordering, failover on `route` ...
```

`decide(route)`:

1. **Endpoint gate.** Only `chat/completions` and `messages` (the two
   endpoints with a `messages` array). `completions`, `embeddings`, `responses`,
   `systemone` and the rest go straight to `fallback` with reason
   `unsupported_endpoint` and no judge call.
2. **Request kind from wire shape** (`classify_kind(payload)`):
   - `new_turn`: the last message has role `user` and carries text that is
     not purely tool results. For Anthropic bodies, a last `user` message whose
     content blocks are all `tool_result` is a continuation.
   - `continuation`: last role `tool`/`assistant`, or an Anthropic
     `tool_result`-only user message.
   - `unknown`: no messages, unparsable. Treated as continuation.
3. **Session key** from the existing `session_key()` (header
   `x-session-id`, then `prompt_cache_key`, then Anthropic
   `metadata.user_id`). Not duplicated; the helper is reused as is.
4. **Incumbent lookup** in a new `DecisionMemory` (below).
5. **Choose the outcome:**

   | kind | session key | incumbent | action |
   |---|---|---|---|
   | new_turn | any | any | classify; apply [selection](#selection) |
   | continuation | yes | yes | reuse incumbent, no judge call (`sticky`) |
   | continuation | yes | no | classify the last genuine user text once, store it (`recovered`) |
   | continuation | no | n/a | `fallback`, no judge call (`keyless_continuation`) |

   A "genuine user text" for recovery is the last `user` message with
   non-tool-result text, found by scanning backwards.
6. **Store** the chosen outcome (and probability vector) against the session
   key after a classification. A degraded (fallback) result is stored too,
   marked `degraded`, so a continuation does not retry a dead judge on every
   tool step; the next new turn tries the judge again.
7. Resolve the outcome through `outcomes` to the target virtual model name and
   return it with the decision record for telemetry.

Explicit overrides need no code: a client that names an outcome virtual model
directly (`model = "complex"`) never enters a decision virtual model, so no
classification occurs. The header-hint extension adds the same for `auto`.

### Classifier input

- Text of the last genuine user message: a string `content`, or the
  concatenation of `text` parts (images are not sent to the judge; Anthropic
  `text` blocks likewise).
- Injected context is stripped before judging. Blocks wrapped in any
  `context_tags` element (`<context …>…</context>`, `<system-reminder>`,
  `<memory>`) are removed by a small non-regex scanner (case-sensitive tag
  names, nested and unterminated tags handled: unterminated strips to the end).
  This ports the pi-smart-router finding: an unmarked 5.5k memory block moved
  a trivial prompt from easy 0.91 to complex 0.45. If nothing remains after
  stripping, fall back to the unstripped text.
- Capped at `max_chars`, keeping the head and tail with an elision marker in
  the middle (instructions often sit at the end of a long paste).
- Empty text -> `fallback`, reason `empty_input`.

### The judge call

`decide` builds a System One body and sends it **through the existing
`proxy_request` path** with the systemone spec rather than writing a second
dispatcher or looping back over HTTP:

```json
{"model": "<judge vm>", "state": {"prompt": "<text>"},
 "questions": {"tier": { "type": "choice", "instructions": "...", "criteria": {...} }}}
```

- The question object is cloned from the pre-built ordered `Value` and
  spliced into the body by key; the body is serialised with
  `serde_json::to_vec` (`preserve_order`). No code path re-parses it into a
  sorted map.
- The inner call reuses everything: model rewrite per target, per-provider
  and per-model circuit breaking, failover across the judge pool, request
  log and telemetry (endpoint `systemone`, route = the judge virtual model,
  `request_id` = `<outer id>.judge`). The judge's own cost is therefore visible
  in `tail` as its own row.
- Because `proxy_request` is async and now (indirectly) calls itself, the
  inner call is `Box::pin`ned. The judge request carries no client headers, so
  client auth, `x-session-id` and traceparent are not forwarded to the judge.
  (traceparent could be forwarded later to link spans; deferred.)
- `tokio::time::timeout(timeout_ms)` wraps the call. On timeout the inner
  future is dropped. Whether dropping mid-attempt leaves provider counters or a
  half-open probe permit consistent needs checking in phase 2 (the existing
  code releases probe permits through `release_probes`); see open question 3.
- Response parse: `answers.tier.choice` (string) and
  `answers.tier.probabilities` (map). Missing or non-choice answer, a choice
  not in `outcomes`, a non-2xx status, or non-JSON is `bad_answer`.

### Selection

A pure function, unit-tested without I/O:

```
choose(probs, cfg, incumbent) -> (outcome, reason)
```

- Argmax of `probabilities` over the configured outcomes. Ties resolve to
  `fallback` (the middle-tier-as-uncertainty rule from pi-smart-router: a tie
  must not escalate or under-serve).
- If the winner's probability is below `min_probability`, or below its
  `outcome_min_probability`, the result is `fallback` with reason
  `low_confidence`. As in pi-smart-router, a suppressed escalation lands on the
  fallback even if a cheaper outcome scored higher, because under-serving past
  the middle bucket is the direction the tie-break already refuses.
- **Hysteresis hook (stretch, designed not built).** `choose` takes
  `incumbent: Option<&Incumbent>` (outcome and its last probability vector).
  v1 ignores it beyond the stickiness table above. The stretch version
  requires a challenger to beat the incumbent's *current* probability by
  `margin` before switching; the margin can grow with prompt size, as in
  pi-smart-router, because a switch discards the upstream prefix cache.
  Config slot reserved: `[decision.<n>.hysteresis]` (`base_margin`,
  `per_mtokens`, `max_margin`), rejected as "not yet supported" if present, so
  adding it later is not a silent behaviour change.

## Session stickiness: `DecisionMemory`

Same shape and limits as `SessionAffinity` (std `Mutex`, bounded
LRU `VecDeque`, TTL, never held across `.await`), storing
`(session_key, decision_name, outcome, degraded, last_seen)`. The key includes
the decision virtual model name so one session can use two `auto` models
independently. Capacity 4096, TTL 1 hour (a decided turn ends long before
that; the TTL only bounds memory and staleness). The lock-free hot-path rule
in `CLAUDE.md` concerns the circuit-breaker probe permit; this map is touched
once per request in a short critical section like `SessionAffinity`, and
nothing here touches `probe_in_flight`.

Interaction with provider affinity: unchanged and orthogonal. After the
outcome virtual model is chosen, `ordered_candidates` pins the session to a
provider *within* that chain. A tier change moves to a different chain and
re-pins, which is exactly the cache-switch cost hysteresis exists to limit.

Hot reload (SIGHUP): `DecisionMemory` lives in `AppState` like
`session_affinity`; the reload path rebuilds config-derived state, so
incumbents are dropped on reload (a session re-classifies on its next turn).
Acceptable and documented; carrying them across is deferred.

## Failure modes

The invariant: **a judge failure never fails the user request.** Every path
below ends at `fallback`, which is a validated non-decision virtual model.

- **Judge pool down / circuit open / all providers failed:** inner
  `proxy_request` returns a non-2xx; reason `judge_failed`. No retry of the
  judge by the decision layer (the pool already failed over).
- **Timeout:** `judge_timeout`.
- **Garbage answer, unknown choice, missing probabilities:** `bad_answer`.
- **Low confidence / tie:** `low_confidence` (not a judge failure, but a
  degradation of the decision to the fallback; counted separately).
- **Empty input / unsupported endpoint / keyless continuation:** `empty_input`,
  `unsupported_endpoint`, `keyless_continuation`.
- **Outcome chain exhausted** (chosen virtual model's providers all down or
  incompatible with the endpoint api): the existing 502/400 behaviour of that
  chain. No automatic spill to `fallback` in v1 (see open question 4).
- **Config invalid at reload:** the existing keep-previous-config reload
  behaviour; the new validation rules are part of `validate`.
- **Judge latency tax:** a judged turn pays up to `timeout_ms` before the real
  call starts. Median warm Kev-class latency is ~100-200 ms; the cap bounds the
  worst case. Streaming responses are unaffected after the decision.

## Telemetry

Existing machinery only; no new subsystem.

1. **`RequestRecord`** (ring buffer behind `/status` and `oxllm tail`) gains
   one optional field, `decision: Option<DecisionRecord>`, skipped when
   `None` (`serde(skip_serializing_if)`), so records for all other requests and
   any consumer of the JSON are unchanged:
   `{ name, outcome, reason, probability, judge_ms }` where `reason` is one of
   `judged | sticky | recovered | low_confidence | judge_failed |
   judge_timeout | bad_answer | empty_input | unsupported_endpoint |
   keyless_continuation`. `route` stays the *outcome* chain that served the
   request; `decision.name` records the entry point (`auto`).
2. **`Counters`** gets a per-decision-model block, reachable from the same
   `route_stats` family (keyed by decision name): `decision_outcomes` (map
   outcome -> `AtomicU64`, fixed at state-build from the config so the hot path
   does no allocation or locking), `decision_degraded` (`AtomicU64` per reason
   class), and a `judge_latency` `Histogram` (existing type, so
   `oxllm status` gets mean/percentiles for free). The `status` JSON adds
   them under each virtual model that has a decision policy; `oxllm status
   --detail targets` renders `auto: easy 41  standard 17  complex 6  | degraded
   3 (judge_timeout 2, low_confidence 1) | judge p50 148ms p95 410ms`.
3. **OTel** (`TelemetryEvent`): one new variant
   `RecordDecision { name, outcome, reason, judge_duration, request_id,
   trace_id, parent_span_id }` and in the worker a counter
   `llm_proxy.decision.outcomes` (attributes `decision`, `outcome`, `reason`)
   and histogram `llm_proxy.decision.judge.duration`, following the existing
   `llm_proxy.*` names. The judge's own HTTP round trip is already an ordinary
   `RecordTransaction` (operation `systemone`).
4. The decision is also logged at `debug` with the probability vector rounded
   to two decimals, never the prompt text (prompts do not enter logs or
   telemetry).

## Recursion guard (summary)

- **Config time:** self-reference and any decision/virtual cycle rejected with
  the cycle path; depth bounded by the existing `MAX_VIRTUAL_MODEL_DEPTH`;
  judge may not be a decision virtual model; fallback may not be one.
- **Request time:** `MAX_DECISION_DEPTH = 3` loop (not recursion) in the
  routing hook. Reaching the cap routes to that model's validated non-decision
  fallback, counted as a degradation `depth_cap`.
- Judge call re-enters `proxy_request` with the systemone spec, which has no
  decision hook, so it cannot recurse into another decision.

## Tests planned for phase 2 (unit, no network)

- Config: round-trip the example; criteria order preserved through parse and
  body serialisation (the load-bearing test, with a non-alphabetical order);
  each validation rule above has a rejecting case, including the `auto -> auto`
  self-reference and a three-node cycle.
- `classify_kind` for OpenAI and Anthropic shapes (tool result, assistant
  last, mixed content).
- Context stripping: wrapped block removed, nested, unterminated, nothing
  left.
- `choose`: argmax, tie -> fallback, below `min_probability`, per-outcome bar.
- `DecisionMemory`: TTL, LRU eviction, key includes decision name.
- Flow with a stub judge (the existing test harness spins stub upstreams, as
  the systemone and failover tests do): judge up, judge returns 500, judge
  hangs past `timeout_ms`, bad answer; assert the request is served by the
  expected outcome chain and the `RequestRecord.decision` fields; continuation
  reuses the incumbent with zero judge calls (stub call counter).
- A live smoke test against a local System One endpoint is manual and not part
  of `cargo test`.

## Extension: header hints (design only)

The companion plugin may send simple context headers. Nothing is parsed in v1.
The hook points are chosen so this adds code, not structure:

- **Request kind.** `classify_kind(payload)` becomes
  `classify_kind(headers, payload)`: a header value (`new_turn`,
  `continuation`, `cache_warm`, `compaction`) wins over wire inference when
  present and valid; unknown values fall through to inference. `cache_warm` and
  `compaction` map to "reuse incumbent, never judge", which is the cache-warm
  correctness requirement (a warm-up must hit the same upstream as the real
  request).
- **Forced outcome.** An `outcome_override` read before step 5 of `decide`;
  if it names a configured outcome, skip the judge, record reason `forced`.
  Unknown names are ignored, not errors.
- **Estimated tokens.** Passed into `choose` (it already takes the incumbent)
  to scale the hysteresis margin without oxllm counting tokens itself, and
  later to filter outcomes whose chains cannot hold the context.
- **Header names** follow the existing `x-` convention (`MODEL_HEADER`,
  `x-session-id`); the exact set is to be agreed with the plugin side before
  anyone implements it, and every name is configurable like
  `session_affinity_header`, not hard-coded. This avoids guessing a parallel
  scheme here.

## Deliberately deferred

- Hysteresis (hook and reserved config only).
- Header hints (above).
- Prefix-hash session identity for keyless clients (branches and compaction
  break it; keyless continuations take the fallback instead).
- Judge-side batching of several questions per call (workload, PII, docs,
  vision routes, budget ceiling). The question map is a single `tier` question
  now, but the answer parse and the body builder take a map of named
  questions, so extra questions slot in without a protocol change.
- Spill from an exhausted outcome chain to the fallback chain.
- Carrying incumbents across SIGHUP.
- Forwarding traceparent to the judge; a judge answer cache keyed on the
  stripped text.
- Responses/completions endpoints (no `messages` array to classify).
- Confidence-gated adoption beyond the simple thresholds, PII trust gating,
  budget ceilings: these are pi-smart-router pipeline stages that belong in a
  later iteration, one per issue.

## Open questions

1. **Judge via `proxy_request` re-entry vs a factored dispatcher.** Re-entry
   is the smallest diff and reuses every guarantee, at the cost of building a
   `Bytes` body and reading a `Response` back. A factored
   `dispatch_json(route, payload)` is cleaner but touches a ~700-line function.
   Recommended: re-entry now.
2. **Empty `virtual_models.auto = []`.** Alternative: make the decision table
   the only declaration and teach `resolve_route`/`/v1/models` about decision
   names. Recommended: the empty entry (one lookup path, no change to
   listing).
3. **Timeout cancellation.** Does dropping the inner future leak a probe
   permit or skew breaker counters? To be verified with a hanging stub; if so,
   run the judge in a spawned task with its own timeout and let it finish.
4. **Spill on exhausted outcome chain.** Should an exhausted `complex` chain
   degrade to `fallback`? Safer for availability, but it silently serves a
   harder request on a weaker model. Recommended: not in v1; if wanted, make
   it explicit with the existing `virtual` group semantics inside the chain
   (list the fallback chain last).
5. **Keyless continuations.** Fallback-without-judge is cheap and honest but
   misroutes a keyless agent loop's tool steps. Is a prefix-hash worth taking
   on in v1 for clients that send no session identity?
6. **Probability source.** Is `answers.<q>.probabilities` stable across the
   System One implementations we care about (llama.cpp router mode vs others)?
   The parse requires it; a score-only judge would need a different selection.
7. **Default context tags.** Stripping `context`/`system-reminder`/`memory`
   mirrors pi-smart-router. Confirm it is right for other clients (Claude Code
   wraps injected reminders in `system-reminder`; others do not mark anything).
