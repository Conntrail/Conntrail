# Trial: GEPA prompt suggestions on `openai/openai-cs-agents-demo` (student-model A/B)

Date: 2026-12-23
Target repo: https://github.com/openai/openai-cs-agents-demo
Repo snapshot: commit `7115e7e`, MIT
Conntrail entry point: `PromptSuggestionPipeline` (`conntrail.gepa`)

## One-line result

A matched A/B on the demo's six-agent airline support backend compared **DeepSeek V4.1
Flash** and **GPT-4o-mini** as the Triage student model, with the same dataset, frozen
24-example holdout, DeepSeek reflection/contrast model, and 48-call GEPA budget:

- **DeepSeek V4.1 Flash student:** holdout **17/24 (70.8%) -> 24/24 (100%)**, +29.2 points,
  paired permutation **p = 0.0089** (gate passed, 7 fixed, 0 regressions), total run cost
  **$0.0466**.
- **GPT-4o-mini student:** holdout **21/24 (87.5%) -> 24/24 (100%)**, +12.5 points, paired
  permutation **p = 0.125** (gate rejected as not significant; only 3 baseline errors were
  available to fix, below the 5 needed for p < 0.05 at n=24), total run cost **$0.0396**.

DeepSeek was **1.18x costlier overall** but had a stronger zero-shot gap to close: it fixed
7 errors versus GPT-4o-mini's 3, giving **~2x better cost-to-fix efficiency** ($0.0067 vs
$0.0132 per fixed holdout example; 150 vs 76 fixed examples per dollar).

## What was instrumented

The demo's `airline.agents.triage_agent` uses the OpenAI Agents SDK to hand off customer
messages to six specialists: Flight Information, Booking and Cancellation, Seat and Special
Services, FAQ, Refunds and Compensation, and Baggage. The trial cloned that agent with
candidate instructions and streamed `Runner.run_streamed`, stopping at the first
`HandoffCallItem` so each rollout measures one routing decision. Every decision ran inside
a Conntrail `NodeInterceptor` (`airline_triage_handoff`) for CPE entropy feedback.

- **A/B design:** only the student model changes; dataset, policy, baseline prompt, frozen
  holdout, reflection/contrast model, and `max_metric_calls` are identical across arms
- Student arms:
  - DeepSeek: `deepseek/deepseek-v4.1-flash` via OpenRouter (Agents SDK alias
    `openai/deepseek/deepseek-v4.1-flash`)
  - GPT-4o-mini: `openai/gpt-4o-mini` via OpenRouter (Agents SDK alias
    `openai/openai/gpt-4o-mini`)
- Contrast and reflection model (both arms): `openrouter/deepseek/deepseek-v4.1-flash`
  (DSPy 3.5 native `lm15` engine; no `litellm` installed)
- Baseline target: the demo's actual `triage_agent.instructions` (1,321 characters
  including the Agents SDK handoff context)
- Policy tested: a company-specific airline routing policy that differs from the generic
  baseline descriptions:
  - every money-back request (refunds, duplicate charges, fee refunds, compensation,
    vouchers) routes to **Refunds and Compensation**, even when it mentions a cancellation,
    seat issue, or bag
  - booking actions without a money-back request route to **Booking and Cancellation**
  - informational policy questions, including baggage allowances and fees, route to **FAQ**
  - active missing, delayed, or damaged bag issues route to **Baggage**
  - flight status, gates, delays, connection risk, and alternate-flight options route to
    **Flight Information**
  - seat changes, seat maps, medical/special seating, and wheelchair/gate assistance route
    to **Seat and Special Services**
- Dataset: 48 examples, 8 per specialist, deterministic split **18 train / 6 val / 24 frozen
  holdout**
- Gate: constraints `max_chars=3000`; paired sign-flip permutation test, `alpha=0.05`,
  `min_holdout=5`; holdout never passed to `dspy.GEPA`
- Budget: `max_metric_calls=48`, `num_threads=1`, `reflection_minibatch_size=6`,
  `use_merge=False`, `skip_perfect_score=False`, `cost_weight=0.0`

### Budget note (why 48 calls)

The original 24-call DeepSeek run in the previous commit produced 17/24 -> 22/24
(p=0.0344, recommended). When re-running from scratch with cost telemetry at 24 calls,
GEPA executed only one iteration and proved nondeterministic: a fresh DeepSeek run ended
`no_change` (candidate tied the seed on valset), and GPT-4o-mini fixed the 3 refund errors
but regressed 3 previously-correct holdout examples (21/24 -> 21/24, rejected). To make the
student comparison fair and give each arm a real optimization loop, both A/B arms were
re-run with `max_metric_calls=48` (3 iterations). Dataset, policy, prompts, holdout and
reflection model are unchanged from the original trial.

## Evidence (matched 48-call A/B)

| Metric | DeepSeek V4.1 Flash student | GPT-4o-mini student |
|---|---:|---:|
| Baseline holdout correct | 17 / 24 (70.8%) | **21 / 24 (87.5%)** |
| Suggested holdout correct | **24 / 24 (100%)** | **24 / 24 (100%)** |
| Delta | **+29.2 points** | +12.5 points |
| Paired permutation p | **0.0089** | 0.1250 |
| Gate | **passed** | rejected (not significant) |
| Fixed / regressions / still wrong | **7 / 0 / 0** | 3 / 0 / 0 |
| Constraint violations | none | none |
| Seed attempts mean task score / entropy | 0.722 / 0.090 | 0.833 / 0.101 |
| Candidate attempts mean task score / entropy | 1.000 / 0.090 | 1.000 / 0.075 |
| Adapter calls / recorded attempts | 96 / 48 | 96 / 48 |
| Pipeline duration | 310.6 s | 290.5 s |

The GPT-4o-mini arm's candidate is a real 21/24 -> 24/24 improvement, but the frozen
24-example holdout only contained 3 baseline errors. Even fixing all 3 gives 3 non-zero
paired differences, whose exact sign-flip p-value is 1/8 = 0.125; the gate correctly refuses
to call that significant at `alpha = 0.05` with `n=24`.

## Cost-to-efficiency

OpenRouter list prices queried 2026-12-23 (USD per million tokens):

| Model | Prompt | Completion | Cache read |
|---|---:|---:|---:|
| `deepseek/deepseek-v4.1-flash` | $0.13 | $0.59 | $0.002 |
| `openai/gpt-4o-mini` | $0.15 | $0.60 | $0.075 |

| Cost / efficiency metric | DeepSeek student | GPT-4o-mini student |
|---|---:|---:|
| Student routing cost | $0.0419 | $0.0347 |
| Contrast + analysis overhead cost | $0.0029 | $0.0029 |
| Reflection cost | $0.0018 | $0.0020 |
| **Total run cost** | **$0.0466** | **$0.0396** |
| Student requests / decisions | 303 / 288 | 288 / 288 |
| Student input tokens (cached) | 372,474 (228,702) | 237,347 (47,616) |
| Student output tokens (reasoning) | 38,607 (30,628) | 4,451 (0) |
| Total input / output tokens | 385,785 / 43,609 | 250,863 / 9,867 |
| **Cost per fixed holdout example** | **$0.00666** | $0.01321 |
| **Fixed holdout examples per $1** | **150.2** | 75.7 |
| **Improvement points per $1** | **625.8** | 315.5 |
| Cost per holdout example | $0.00194 | $0.00165 |

Accounting: student token usage was captured from the Agents SDK's response usage
(including cached and reasoning tokens) and priced with cache-read rates; contrast usage
comes from Conntrail `trace.analysis_overhead`; reflection usage comes from DSPy's
`track_usage()` tracker. Estimates use list prices, not an invoice.

The DeepSeek student spent ~4.4x more output tokens (30.6k reasoning tokens) and made 15
extra requests, making the overall run 18% costlier. But it closed a much larger baseline
gap (7 fixes vs 3), so its cost per fixed holdout example and improvement points per dollar
are **~2x better**. GPT-4o-mini was the stronger zero-shot router on this policy but left
less headroom and insufficient holdout power for the significance gate.

## What GEPA proposed

- **DeepSeek arm (`runs/deepseek-v4.1-flash/suggestion.diff`)**: replaced the single
  routing sentence with specialist responsibilities plus explicit distinctions — refund
  requests (including "cancel and refund") go to Refunds and Compensation; baggage
  fee/allowance questions go to FAQ while active missing/delayed/damaged bags stay with
  Baggage; seat and cancellation actions go directly to their specialists; single handoff
  and `get_trip_details` guidance retained.
- **GPT-4o-mini arm (`runs/gpt-4o-mini/suggestion.diff`)**: similar structured specialist
  list plus routing clarifications — any refund/compensation mention goes to Refunds and
  Compensation even with baggage; baggage allowance inquiries route to FAQ, not Baggage;
  cancellation without explicit refund goes to Booking; plus extra ambiguous-case examples
  (seat changes, rebooking, flight status).

## Before / after on the frozen holdout

The baseline DeepSeek student misrouted all four FAQ baggage-policy questions to `Baggage
Agent` and misrouted three refund cases (cancellation-refund to Booking, two baggage-fee
refunds to Baggage). Its suggested prompt fixes all 7 with no regressions. The baseline
GPT-4o-mini student already handled the FAQ baggage-policy questions correctly and only
misrouted the same three refund cases; its suggested prompt fixes all 3 with no
regressions. Exact per-example predictions are in each run's
`holdout_before_after.json`.

## Artifacts

- `dataset.json` — 48 routing examples, specialist list, and the tested policy
- `harness.py` — reproducible Conntrail integration harness with token/cost telemetry
- `report.json` — combined machine-readable A/B summary
- `runs/deepseek-v4.1-flash/` — `suggestion.json`, `suggestion.diff`,
  `holdout_before_after.json`, `telemetry.json`
- `runs/gpt-4o-mini/` — `suggestion.json`, `suggestion.diff`,
  `holdout_before_after.json`, `telemetry.json`

## Reproduce

```bash
# From the Conntrail repo root; use a trial venv with conntrail[gepa],
# openai-agents, openai-chatkit, openai, and python-dotenv (no litellm needed)
# DeepSeek student arm (default):
OPENAI_CS_DEMO_BACKEND=/path/to/openai-cs-agents-demo/python-backend \
PYTHONPATH=src:. python docs/trials/2026-12-23-openai-agents-demo/harness.py \
  --max-metric-calls 48 \
  --out /tmp/deepseek_suggestion.json \
  --diff-out /tmp/deepseek_suggestion.diff \
  --holdout-out /tmp/deepseek_holdout.json \
  --telemetry-out /tmp/deepseek_telemetry.json

# GPT-4o-mini student arm:
OPENAI_AGENT_MODEL=openai/openai/gpt-4o-mini \
OPENAI_GUARDRAIL_MODEL=openai/openai/gpt-4o-mini \
OPENAI_CS_DEMO_BACKEND=/path/to/openai-cs-agents-demo/python-backend \
PYTHONPATH=src:. python docs/trials/2026-12-23-openai-agents-demo/harness.py \
  --max-metric-calls 48 \
  --out /tmp/gpt_suggestion.json \
  --diff-out /tmp/gpt_suggestion.diff \
  --holdout-out /tmp/gpt_holdout.json \
  --telemetry-out /tmp/gpt_telemetry.json
```

`OPENROUTER_API_KEY` must be in the repo-root `.env` (never commit it). The reflection
model defaults to `openrouter/deepseek/deepseek-v4.1-flash` in both arms.

## Caveats and observations for the write-up

- The baseline is the demo's real Triage Agent prompt; the tested policy is a
  company-specific override. This is a policy-learning trial, not a claim that the demo's
  generic prompt is weak.
- Cost figures are estimated from OpenRouter list prices and token counts, not billed
  invoices; contrast overhead does not break out cached tokens.
- Student calls use the OpenAI SDK through the Agents SDK, not LangChain, so Conntrail's
  LangChain cost callback sees no routing tokens; the harness captures Agents SDK usage
  separately. `cost_weight` remains `0.0`.
- Both arms used DeepSeek V4.1 Flash for reflection/contrast; the GPT-4o-mini arm differs
  only in the student model. DeepSeek student ran with the demo's default reasoning
  behavior (30.6k reasoning tokens); GPT-4o-mini is non-reasoning.
- One run per arm; LLM nondeterminism and budget sensitivity are real (see budget note).
  The frozen holdout is small (24 examples), so the GPT-4o-mini arm's 3-error improvement
  cannot pass the significance gate even at 100% candidate accuracy.
- The two arms' baseline accuracies differ (17/24 vs 21/24), so the efficiency ratio
  measures *cost per fixed error on this trial*, not an intrinsic per-token model ranking.

## Video showcase notes

A 60-90 second segment could show:

1. The repo: OpenAI's customer-service agents demo with Triage Agent handing off to six
   airline specialists.
2. The policy: "money-back requests always go to Refunds and Compensation, even when the
   customer mentions a cancellation or a bag; baggage fee *questions* go to FAQ."
3. The A/B setup: same frozen holdout, same harness, same DeepSeek reflection; student
   model is DeepSeek V4.1 Flash vs GPT-4o-mini.
4. The results table: both reach 24/24; DeepSeek moves 17/24 -> 24/24, p = 0.0089, gate
   passed; GPT-4o-mini moves 21/24 -> 24/24 but p = 0.125, gate rejects because only 3
   errors were left to fix.
5. The cost beat: $0.0466 vs $0.0396 total; $0.0067 vs $0.0132 per fixed error — DeepSeek
   costs 18% more overall but delivers ~2x more fixes per dollar on this trial.
6. The takeaway: holdout gating and cost telemetry together show *whether* an optimization
   is trustworthy and *what it cost per real improvement*; Conntrail recommends the change
   and never applies it automatically.
