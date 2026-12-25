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

## HYP-2026-12-25-03 — label replay, no new requests

The replacement pilot completed 54/54 requests with no generation failures and
$0.00642474 in provider-reported cost. An audit of all seven rows marked
incorrect found the right arithmetic value followed by a period, such as
`Answer: 323.`. The original exact-answer parser required a bare digit at the
end and wrongly labeled these rows. The raw manifest, rows, summary, chart,
and COMPLETE status remain immutable.

Correction rule: Extract an integer only from a final `Answer: <integer>`
field, allowing one optional final period and trailing whitespace. Compare it
with the expected value frozen in the original prompt manifest. Recompute the
label for every raw row, including those already marked correct. Preserve
scores, latency, tokens, cost, and response text. The replay must bind the raw
artifact digests, verify the exact source rows and archived examples with and
without a final period, and write a new report and chart under a new directory.

The audit predicts seven changed labels and 54 correct answers under this
specific rule. A different count, an unparsed response, an altered source row,
or a digest mismatch fails the replay. This corrects a parser label; it does
not claim wider task accuracy or a model-quality winner.

## HYP-2026-12-25-04 — new objective task screen

Question: Do the three low-cost synchronous models retain exact-answer
accuracy on new, more varied tasks, and how do their request latency, reported
cost, and HyperTune score spread compare under the same two temperatures?

Domain: Five new public prompts cover multi-step arithmetic, inventory,
travel-time calculation, transaction filtering, and a directed shortest path.
The models are `deepseek/deepseek-v4.1-flash-1214`,
`meta/muse-glimmer-1.5`, and `upstage/solar-mini-4-5`. Two temperatures
(0.3 and 0.8), two repeats, fixed low reasoning effort, and a 512-token cap
give 60 planned requests. One worker, a $0.01 provider-reported-cost stop,
and a 600-second wall limit bound the run. The local cost stop can overshoot
by one request; errors lacking usage leave the actual total uncertain.

Independent reference calculations, checked with Python before freezing the
manifest: expression `(18-5)*7-84//4+9 = 79`; inventory
`120-35+8-17-9 = 67`; moving time `75+85 = 160` minutes; approved net
`17-4+23 = 36`; directed path minimum
`min(4+3+2, 4+12, 10+2, 15) = 9`. The prompt wording and expected values
will be frozen verbatim in the manifest. These cases were written after the
first pilot and were not used in it; they are a small screening set, not a
representative or blinded model-quality benchmark.

Falsifiers: A reference mismatch, failed source/runtime preflight, missing
shared model controls, incomplete output, or a mismatched artifact digest
prevents a completed comparison. Incorrect answers and provider failures are
retained as outcomes. A model's higher heuristic score without higher exact
accuracy does not establish a better default.

Planned evidence: committed manifest and source digests before execution;
per-request raw text, exact-answer label, score, latency and usage; a status
and summary with hashes; and a chart of score spread, answer rate, median
latency, and reported cost. Any default-model decision requires a broader
task set and replication.
