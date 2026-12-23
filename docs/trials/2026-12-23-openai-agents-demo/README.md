# Trial: GEPA prompt suggestions on `openai/openai-cs-agents-demo`

Date: 2026-12-23
Target repo: https://github.com/openai/openai-cs-agents-demo
Repo snapshot: commit `7115e7e`, MIT
Conntrail entry point: `PromptSuggestionPipeline` (`conntrail.gepa`)

## One-line result

On the demo's six-agent airline support backend, Conntrail optimized the Triage Agent's
routing instructions against a company-specific routing policy. On a frozen 24-example
holdout the baseline routed **17/24 (70.8%)** correctly and the suggested prompt routed
**22/24 (91.7%)**, a **+20.8 point** improvement with paired permutation **p = 0.0344**
(gate passed, no constraint violations, 5 fixed, 0 regressions).

## What was instrumented

The demo's `airline.agents.triage_agent` uses the OpenAI Agents SDK to hand off customer
messages to six specialists: Flight Information, Booking and Cancellation, Seat and Special
Services, FAQ, Refunds and Compensation, and Baggage. The trial cloned that agent with
candidate instructions and streamed `Runner.run_streamed`, stopping at the first
`HandoffCallItem` so each rollout measures one routing decision. Every decision ran inside
a Conntrail `NodeInterceptor` (`airline_triage_handoff`) for CPE entropy feedback.

- Student model (Triage routing): `deepseek/deepseek-v4.1-flash` via OpenRouter
  (Agents SDK model alias `openai/deepseek/deepseek-v4.1-flash`, which the SDK strips to the
  OpenRouter slug)
- Contrast and reflection model: `openrouter/deepseek/deepseek-v4.1-flash` (DSPy 3.5 native
  `lm15` engine; no `litellm` installed)
- Baseline target: the demo's actual `triage_agent.instructions` (1,321 characters
  including the Agents SDK handoff context), not a weakened placeholder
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
- Budget: `max_metric_calls=24`, `num_threads=1`, `reflection_minibatch_size=6`,
  `use_merge=False`, `cost_weight=0.0`

## Evidence

| Metric | Baseline | Suggested prompt |
|---|---:|---:|
| Holdout correct | 17 / 24 | **22 / 24** |
| Holdout mean task score | 0.708 | **0.917** |
| Delta | | **+0.208** |
| Paired permutation p-value | | **0.0344** |
| Gate | | **passed** |
| Constraint violations | | none |
| Fixed holdout cases / regressions / still wrong | | **5 / 0 / 2** |

`prompt_attempt` evidence showed seed mean task score 0.722 across 18 recorded attempts and
candidate mean task score 0.917 across 12 recorded attempts during GEPA, while the
independent frozen holdout moved from 17/24 to 22/24.

Seed / candidate rollout entropy was 0.090 / 0.101 (boundary traces 4 / 3, zero fragile in
both). GEPA's accepted candidate improved the task metric; the CPE stability feedback was
available but did not make the accepted prompt measurably more stable under paraphrase in
this run.

## What GEPA proposed

The suggestion replaces the single-sentence routing instruction with a structured list of
all six specialist responsibilities plus explicit routing rules. The key learned policy
rules are:

```diff
--- current/airline.triage_agent.instructions
+++ suggested/airline.triage_agent.instructions
@@
- You are a helpful triaging agent. Route the customer to the best agent: Flight Information for status/alternates, Booking and Cancellation for booking changes, Seat and Special Services for seating needs, Baggage for missing bags, allowances and fees, FAQ for other policy questions, and Refunds and Compensation for disruption support.
+
+You are a helpful triaging agent. Route the customer to the best agent based on the following rules:
+
+- **Flight Information Agent**: For flight status, delays, cancellations, or alternate flight options.
+- **Booking and Cancellation Agent**: For booking changes (e.g., modifying dates, passenger details) and cancellations that do not involve refunds or compensation.
+- **Seat and Special Services Agent**: For seat selection, upgrades, or special assistance requests (e.g., medical needs, wheelchair, unaccompanied minors).
+- **Baggage Agent**: For missing, delayed, or damaged baggage, as well as baggage allowances and fees.
+- **FAQ Agent**: For general policy questions, including baggage fees, carry-on rules, and other non-transactional inquiries.
+- **Refunds and Compensation Agent**: For refund requests, compensation claims, or disruption support (e.g., flight cancellations, delays, denied boarding).
+
+**Important routing rules:**
+- If the request is about canceling a booking and explicitly mentions a refund or compensation, route to **Refunds and Compensation Agent**.
+- If the request is about baggage fees or allowances (e.g., "How much does an extra checked bag cost?"), route to **FAQ Agent**.
+- For missing, delayed, or damaged baggage, route to **Baggage Agent**.
+- For seat requests, including those for medical reasons, route to **Seat and Special Services Agent**.
```

The full diff also retains the original `get_trip_details` guidance and single-handoff
instructions. See `suggestion.diff` for the exact artifact.

## Before / after on the frozen holdout

The baseline misrouted all four FAQ baggage-policy questions to `Baggage Agent` and
misrouted cancellation-refund and baggage-fee-refund requests to Booking or Baggage. The
suggested prompt fixed all four FAQ cases and the cancellation-refund case (5 fixed, 0
regressions). Two baggage-fee-refund cases remain wrong, both still routed to
`Baggage Agent`:

- "My suitcase was delayed; please refund the checked bag fee."
- "My luggage was damaged; please reimburse the baggage fee."

The accepted prompt retained a line saying Baggage handles "baggage allowances and fees"
alongside the FAQ rule for baggage fees, and it did not add an explicit "baggage-fee refunds
go to Refunds and Compensation" rule. An earlier reflection candidate did include that
explicit rule, but it was not the candidate selected by the gate. Exact per-example
before/after predictions are in `holdout_before_after.json`.

## Artifacts

- `suggestion.json` - full `PromptSuggestion` artifact from Conntrail (id, run id, metrics,
  holdout gate, rationale, constraints, suggested prompt)
- `suggestion.diff` - unified diff only
- `dataset.json` - 48 routing examples, specialist list, and the tested policy
- `holdout_before_after.json` - per-example independent evaluation of baseline vs suggested
- `harness.py` - reproducible Conntrail integration harness
- `report.json` - machine-readable summary

## Reproduce

```bash
# From the Conntrail repo root; use a trial venv with conntrail[gepa],
# openai-agents, openai-chatkit, openai, and python-dotenv (no litellm needed)
OPENAI_CS_DEMO_BACKEND=/path/to/openai-cs-agents-demo/python-backend \
PYTHONPATH=src:. python docs/trials/2026-12-23-openai-agents-demo/harness.py \
  --max-metric-calls 24 \
  --out /tmp/suggestion.json --diff-out /tmp/suggestion.diff \
  --holdout-out /tmp/holdout_before_after.json
```

`OPENROUTER_API_KEY` must be in the repo-root `.env` (never commit it). The harness defaults
both the demo's student model and the Conntrail contrast/reflection model to DeepSeek V4.1
Flash; the trial venv had no `litellm` installed.

## Caveats and observations for the write-up

- The baseline is the demo's real Triage Agent prompt, but the tested policy is a
  company-specific override that differs from the generic agent descriptions. The trial
  demonstrates learning and enforcing that policy from examples, not beating the demo's
  prompt on generic requests.
- The student calls the OpenAI SDK through the Agents SDK, not LangChain, so Conntrail's
  LangChain cost callback saw no routing-token usage. `cost_weight` was therefore `0.0`;
  token/cost fields in the artifact are `null`.
- The `p = 0.0344` result is significant at `alpha = 0.05` but leaves two similar
  baggage-fee-refund edge cases unfixed. Raising the metric-call budget or adding an explicit
  bag-fee-refund example to the training split would be reasonable follow-up experiments.
- DeepSeek V4.1 Flash was used for both the student and reflection roles in this fresh run.

## Video showcase notes

A 60-90 second segment could show:

1. The repo: OpenAI's customer-service agents demo with Triage Agent handing off to six
   airline specialists.
2. The policy: "money-back requests always go to Refunds and Compensation, even when the
   customer mentions a cancellation or a bag; baggage fee *questions* go to FAQ."
3. The baseline: 17/24 on the frozen holdout; show the failure list (FAQ baggage-policy
   questions routed to Baggage; cancellation refund routed to Booking).
4. The suggestion: the diff adds structured specialist roles and explicit routing rules
   (read the refund and baggage-fee rules aloud).
5. The result: 22/24, p = 0.0344, gate passed, 5 fixed and 0 regressions; Conntrail
   recommends the change and never applies it automatically. The two remaining
   baggage-fee-refund edge cases are the natural "next iteration" beat.
