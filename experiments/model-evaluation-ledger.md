# Model evaluation decision ledger

## HYP-2026-12-25-01 — bounded OpenRouter pilot

Question: Across three inexpensive synchronous OpenRouter models, how much do
HyperTune's heuristic scores and exact-answer rates vary under two shared
temperature settings and three repeated calls per prompt?

Domain: Three public arithmetic prompts, `tencent/hy4.1-flash`,
`deepseek/deepseek-v4.1-flash-1214`, and `upstage/solar-mini-4-5`; 54 planned
requests, one worker, 128 output tokens per request, $0.01 reported-cost stop,
and a bounded wall-clock run. The manifest freezes exact prompts, settings,
order seed, environment, code digests, and output directory.

Assumptions: The models continue to advertise `temperature` and `max_tokens`.
OpenRouter's completed-response `usage.cost` is a usable per-request charge
record. Requests that fail before usage arrives may still be charged. The local
cost stop can exceed its threshold by one completed request; the API key's own
credit limit is the hard provider-enforced boundary.

Falsifier: A missing shared control, an incomplete response-usage record, a
failed source preflight, or mismatched persisted digests prevents a completed
comparison. Rank reversals, errors, or score/correctness disagreement count as
outcomes, not reasons to discard a sample.

Planned evidence: Frozen manifest, per-request response and usage rows,
tamper-checked summary, chart of score/correctness/latency/cost/failures, and
verification output. This small, easy-task pilot does not establish general
model quality or a best hyperparameter setting.

## HYP-2026-12-25-02 — replacement pilot

The first run was interrupted after 22 attempts: six Solar Mini responses had
text and 16 Tencent/DeepSeek attempts returned adapter errors. A direct Tencent
probe at the same 128-token cap returned `finish_reason: length`, empty visible
content, and billed completion tokens. The partial directory remains
`IN_PROGRESS` and is excluded from comparison claims.

The replacement keeps the three prompts, two temperatures, three repeats, and
$0.01 reported-cost stop. It uses `deepseek/deepseek-v4.1-flash-1214`,
`meta/muse-glimmer-1.5`, and `upstage/solar-mini-4-5`, with a shared 512-token
cap and fixed low reasoning effort. Separate small probes returned visible
text for each of these models under those controls. A new manifest and fresh
output directory are required because the model set, controls, and code changed.
