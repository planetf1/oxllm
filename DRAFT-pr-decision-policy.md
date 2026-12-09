# PR title

feat: decision routing policy (`policy = "decision"`)

# Body

## User impact

Clients with no model-selection logic of their own (scripts, editors,
one-shot tools) can now set `model = "auto"` and get a sensible tier per
request: a local decision model classifies each new user turn (easy /
standard / complex, or any configured choice set) and oxllm routes to the
virtual model mapped to the winning outcome. Each outcome is an ordinary
virtual model with its own policy, failover and circuit breaking, so
"primary/backup per decision" needs no new mechanism. A judge failure,
timeout or unusable answer degrades to the configured fallback outcome —
never fails the user request — and sessions stick to their tier so an
agent tool loop does not flip models mid-turn.

## What it does

- `[policies] auto = "decision"` plus an `[decision.auto]` table: the judge
  virtual model, the outcome → virtual-model map, the fallback outcome, the
  classification question, `timeout_ms`, per-outcome probability bars and a
  hysteresis margin. Fail-loud validation: outcome/criteria key agreement,
  acyclic decision chains capped at 3, the judge pool must have an
  OpenAI-format provider, decision models cannot be `virtual =`-spliced.
- Only new user turns are classified; tool-result continuations and
  assistant prefill reuse the session's incumbent. Injected context blocks
  (`<context>`, `<system-reminder>`, `<memory>`) are stripped from the
  judged text — matched pairs only, so `#include <memory>` in a genuine
  question survives.
- Sessions (and keyless clients, via a conversation fingerprint) stick to
  their outcome; a challenger must beat the incumbent by a probability
  margin (default 0.2) before a switch, because a switch re-bills the
  upstream prompt cache.
- The judge call re-enters the normal proxy path in a spawned task: model
  rewrite, breakers, failover and request records all apply; the decision
  waits with a timeout but never cancels the attempt mid-flight, and judge
  error bodies are redacted from records (they can echo the classified
  prompt).
- Telemetry: per-decision outcome/reason counters, judge latency histogram,
  a `decision` field on request records (`oxllm tail` shows
  `auto->complex (judged 0.71)`), OTel `llm_proxy.decision.*` metrics, and
  a `/status` problem after 5 consecutive judge failures so a
  misconfigured judge cannot degrade silently.

Design doc: `docs/decision-routing.md` (reviewed in four independent
passes before implementation).

## Testing

- Unit: config validation (each rule has a rejecting case, including
  self-reference, a three-node cycle and the depth cap at exactly 3 vs 4);
  TOML criteria key order preserved end to end (load-bearing for the
  decision, non-alphabetical order asserted); request-kind inference for
  OpenAI and Anthropic wire shapes; matched-pair tag stripping
  (`#include <memory>` case); fingerprint stability and separation;
  selection (argmax, ties, bars, hysteresis hold/switch); decision memory
  TTL and capacity eviction.
- Integration (stub upstreams): judged new turn routes to the winning
  chain with the expected record fields; continuation and keyless
  continuation reuse the incumbent with zero judge calls; judge 500 holds
  the incumbent; judge timeout and garbage answers degrade to the fallback
  without stalling; `/status` reports the decision route as the fallback
  chain's health (not `down`), `/v1/models` lists it, and the degradation
  problem appears after repeated judge failures.
- Gates on the final tree: `cargo test` 217 passed / 0 failed (four
  consecutive clean full runs), `cargo clippy --workspace --all-targets --
  -D warnings` exit 0, `cargo fmt --check` exit 0.
- Known flake, reported and unrelated:
  `cli_lifecycle::shutdown_deadline_exits_despite_hung_request` fails
  intermittently under parallel load when another test takes the port that
  `free_port()` released. `free_port()` binds `:0`, drops the listener, and
  the daemon claims the port later, so two parallel tests can pick the same
  port: a pre-existing TOCTOU race in the test harness. It was hit once
  during this branch's gate runs, passed 3/3 in isolation, and four
  subsequent full-suite runs were clean. Untouched by this branch; worth its
  own fix (bind-and-hold, or retry on `EADDRINUSE`).

## Post-review fixes

Two cold review passes followed the first implementation; three rounds of
fixes are in this branch.

**Round one** found five correctness defects, each now fixed with a test
that fails on the old code (verified by restoring each bug and rerunning):

- `strip_context_tags` discarded all text *before* a matched tag, so a
  question followed by a trailing reminder block was classified as empty
  and took the fallback for the whole session. The prefix is kept, a stray
  `<` no longer swallows a later opener, and tabs are recognised in nested
  tags.
- Hysteresis compared challengers against the incumbent's *stored*
  probability instead of its probability in the current answer, pinning
  sessions to one confident early classification.
- The `/status` consecutive-degradation guard was reset by non-judge
  reasons (sticky tool steps) and did not count judge-failure holds, so it
  never fired under agent traffic. Only judge attempts move the counter
  now, and the integration test drives real requests.
- A judge answer naming none of the configured outcomes (drifted criteria)
  routed as `judged`; it now degrades with `bad_answer`.
- Endpoint identity compared `const` spec pointers, which thin-LTO builds
  may duplicate.

Also: probe permits are handed into `feedback_entry` as a guard and
disarmed per scope only after each release; a stale incumbent outcome
after reload is treated as no incumbent; an unmapped outcome defaults to
the fallback's chain; `DecisionMemory` no longer evicts on refresh.

**Round two** (a mutation-testing verification of those fixes) left four
items, all done here:

- Stripping is linear. A `<` only looks ahead for its `>` when it could
  actually open a configured tag (tag name as a prefix plus a legal
  delimiter: `>`, space, tab, newline, carriage return); otherwise one byte
  is copied and the scan continues. Two earlier versions were quadratic on
  adversarial input — a stray `<` (359 ms at 400 KB) and, after that fix,
  a tag *prefix* such as `<contextual ` (221 ms at 400 KB, 873 ms at
  800 KB, measured in release). Both are now ~2-4 ms at those sizes, and
  scaling tests for each shape fail the old code.
- Endpoint identity is an explicit `EndpointKind` field, not the
  `operation` telemetry label, so renaming a label cannot change routing. A
  `/v1/messages` decision test now covers the Anthropic arm end to end,
  including the `tool_result` plus reminder-text continuation shape.
- Two claims the previous commit message made without the code behind them
  are now real: a judge task `JoinError` is logged with its reason, and the
  timeout test proves the judge task *runs to completion* after the
  decision times out (its own terminal record appears and its semaphore
  permit returns). That assertion fails if the task is aborted instead of
  detached, which the earlier permit-only check did not catch.
- The drop-guard test asserts the request was in flight (both permits held,
  then the aborted handler reports `cancelled`, not finished), and a
  nested-tag tab case was added.

## Notes for reviewers## Notes for reviewers

- Stacked on the probe-permit drop-guard fix (`fix/probe-permit-drop-guard`):
  the spawned-task judge design does not depend on it, but the branches
  touch the same code and are ordered so this one merges cleanly after.
- Observability without an OTel backend: `/status` carries `decision_stats`
  on each decision route (per-outcome and per-reason counts, judge count,
  mean, p50, p95), next to `outcome_gaps`. Counts reset on config reload
  (the OTel counters persist). The `oxllm status` text view does not render
  them yet.
- Nested decision outcomes (an outcome that points at another decision
  model) reach the inner router, which runs its own judge and its own
  coverage check; `outcome_gaps` and the load-time warning follow the nesting
  and name the inner router.
- Mixed-format outcome pools: an outcome chain with no provider for the
  requesting client's format degrades to the fallback outcome with reason
  `outcome_unavailable` (record, tail and counters show the skip; the
  session keeps its incumbent); when the fallback also lacks the format the
  request fails with a 400 naming both outcomes and the format, leaving a
  record. Load time warns without rejecting, and `/status` lists the gaps on
  the decision route's `outcome_gaps`. Any number of named decision routers
  coexist (`auto`, `docs`, ...) with isolated session memory.
- Deferred by design (see the design doc): size-scaled hysteresis, header
  hints from harness-side routers, multi-question judge calls, spill from
  an exhausted outcome chain to the fallback.
