# Trial: GEPA prompt suggestions on `2FastLabs/agent-squad`

Date: 2026-12-23
Target repo: https://github.com/2FastLabs/agent-squad
Repo snapshot: commit `c458e63`, 7,821 stars, Apache-2.0
Conntrail entry point: `PromptSuggestionPipeline` (`conntrail.gepa`)

## One-line result

A deliberately minimal AgentMatcher classifier prompt scored **11/19 (57.9%)** on a frozen
support-routing holdout. GEPA proposed explicit routing guidelines and the resulting prompt
scored **19/19 (100%)**, a **+42.1 point** improvement with paired permutation **p = 0.0052**
(gate passed, no constraint violations).

## What was instrumented

`agent-squad` routes a user message to one of several specialist agents through its
`OpenAIClassifier` and `Classifier.prompt_template` ("AgentMatcher") flow. The trial wrapped
the classifier decision in a Conntrail `NodeInterceptor` (`agent_squad_router`) so every
rollout produced a routing trace and CPE entropy feedback.

- Classifier/student model: `openai/gpt-4o-mini` via OpenRouter
- Contrast and reflection model: `openrouter/deepseek/deepseek-v4.1-flash`
- Baseline target: a deliberately minimal `AgentMatcher` prompt template (the repo's full
  4,816-character built-in prompt was already strong, so the minimal baseline gave GEPA real
  policy headroom, like a team starting from a placeholder prompt on an existing codebase)
- Policy tested: four support agents (`helpdesk-agent`, `billing-agent`, `incident-agent`,
  `retention-agent`); cancellations, downgrades, refunds, and retention-risk messages route
  to `retention-agent` even when the message mentions billing
- Dataset: 48 examples, 24 retention and 8 per other agent; deterministic split
  **19 train / 4 val / 19 frozen holdout**
- Gate: constraints `max_chars=3000`; paired sign-flip permutation test, `alpha=0.05`,
  `min_holdout=5`; holdout never passed to `dspy.GEPA`
- Budget: `max_metric_calls=24`, `num_threads=1`, `reflection_minibatch_size=6`,
  `use_merge=False`, `cost_weight=0.0`

## Evidence

| Metric | Baseline | Suggested prompt |
|---|---:|---:|
| Holdout correct | 11 / 19 | **19 / 19** |
| Holdout mean task score | 0.579 | **1.000** |
| Delta | | **+0.421** |
| Paired permutation p-value | | **0.0052** |
| Gate | | **passed** |
| Constraint violations | | none |
| Fixed holdout cases / regressions | | 8 / 0 |

`prompt_attempt` evidence showed seed mean task score 0.750 across 16 recorded attempts
and candidate mean task score 0.900 across 10 recorded attempts during GEPA, while the
independent frozen holdout moved from 11/19 to 19/19.

## What GEPA proposed

The suggestion adds explicit routing guidelines to the minimal baseline:

```diff
--- current/agent_squad_classifier.prompt_template
+++ suggested/agent_squad_classifier.prompt_template
@@ -8,4 +8,10 @@
 {{HISTORY}}
 </history>
 
+Routing guidelines:
+- Choose 'retention-agent' when the user expresses intent to cancel, pause, close, downgrade, or stop using the service, or when they mention switching providers, moving to a free tier, or cutting costs by reducing their plan. This includes requests for refunds that are tied to cancellation or downgrade decisions.
+- Choose 'billing-agent' for payment-related issues that do not involve cancellation or downgrade, such as duplicate charges, refunds for billing errors, or payment method updates.
+- Choose 'incident-agent' for security incidents, unauthorized access, or urgent technical problems.
+- For other requests, select the most appropriate agent based on the agent descriptions.
+
 Reply with the selected agent id and a confidence.
```

## Native lm15 rerun (after removing the LiteLLM requirement)

After switching `make_lm` to DSPy 3.5's native `lm15` engine (`engine="lm15"`,
`reasoning_effort="none"`), the same dataset/settings were rerun in a fresh
venv with **no `litellm` installed**. One setup gap surfaced first: a venv with
only `conntrail[gepa]` lacked `langchain-openai`, so the default OpenRouter
contrast call logged `analysis failed ... No module named 'langchain_openai'`
and attempts had null entropy. `langchain-openai` is now included in the
`gepa` extra; the proper rerun below has real traces.

| Metric | Original run | Native lm15 rerun |
|---|---:|---:|
| Status | recommended | recommended |
| Holdout correct | 11/19 -> 19/19 | 11/19 -> **18/19** |
| Holdout mean | 0.579 -> 1.000 | 0.579 -> 0.947 |
| Delta | +0.421 | +0.368 |
| Paired permutation p | 0.0052 | 0.0087 |
| Gate | passed | passed |
| Fixed / still wrong / regressions | 8 / 0 / 0 | 7 / 1 / 0 |
| Seed attempts mean score / entropy | 0.750 / 0.101 | 0.8125 / 0.139 |
| Candidate attempts mean score / entropy | 0.900 / 0.162 | 0.900 / 0.081 |

Both runs pass the gate; the small differences are LLM nondeterminism in
reflection/rollouts, not an engine regression. The native rerun also reduced
mean recorded entropy (0.139 -> 0.081; boundary 5 -> 2) whereas the original
run's accepted candidate had higher entropy. One retention edge case remained
unfixed in the rerun: "I need a refund for the unused portion of my prepaid
plan." The rerun's suggestion and per-example results are under
`native-rerun/` (`suggestion.json`, `suggestion.diff`,
`holdout_before_after.json`, `report.json`).

## Before / after on the frozen holdout (original run)

The baseline misrouted 8 retention-policy cases to `billing-agent` because the baseline
prompt only knew the generic `retention-agent` description. The suggested prompt fixed
all 8 with no regressions:

- "We need to cancel half of our licenses and reduce the bill."
- "Please switch my account to the free plan and refund this month."
- "I am canceling all three workspaces and want a refund."
- "Can you cancel the renewal that is scheduled for tomorrow?"
- "We want to downgrade to the basic plan next cycle."
- "I need a refund for the unused portion of my prepaid plan."
- "We paid annually but are closing the account; can we get a prorated refund?"
- "Stop the automatic renewal and refund the latest charge."

Exact per-example before/after predictions are in `holdout_before_after.json`.

## Artifacts

- `suggestion.json` — full `PromptSuggestion` artifact from Conntrail (id, run id, metrics,
  holdout gate, rationale, constraints, suggested prompt)
- `suggestion.diff` — unified diff only
- `dataset.json` — 48 routing examples and agent descriptions
- `holdout_before_after.json` — per-example independent evaluation of baseline vs suggested
- `harness.py` — reproducible Conntrail integration harness
- `report.json` — machine-readable summary

## Reproduce

```bash
# From the Conntrail repo root; use a trial venv with agent-squad, openai and python-dotenv
PYTHONPATH=src:. python docs/trials/2026-12-23-agent-squad/harness.py \
  --max-metric-calls 24 --out /tmp/suggestion.json --diff-out /tmp/suggestion.diff
```

`OPENROUTER_API_KEY` must be in the repo-root `.env` (never commit it).

## Caveats and observations for the write-up

- The baseline is intentionally minimal for policy headroom; this trial demonstrates
  learning a company-specific routing policy from examples, not beating agent-squad's
  full built-in prompt on generic queries.
- The classifier uses the OpenAI SDK directly, not LangChain, so Conntrail's LangChain
  cost capture saw no classifier token usage. `cost_weight` was therefore set to `0.0`;
  token/cost fields in the artifact are `null`. A production adapter can stamp usage
  itself or route through a LangChain client.
- Task accuracy improved from 57.9% to 100%, while recorded rollout entropy did not drop
  (0.101 -> 0.162; zero fragile decisions in both). GEPA's accepted candidate optimized the
  task metric; the CPE stability feedback was available but did not make the accepted
  prompt measurably more paraphrase-stable in this run.
- During the trial, Conntrail's `make_lm` used LiteLLM-style `extra_body`, which forced
  DSPy onto its optional LiteLLM compatibility engine. That was fixed separately by
  switching to DSPy 3.5's native lm15 engine (no LiteLLM dependency). This trial's
  original run needed a temporary `litellm` install in the trial venv; the repo fix makes
  that unnecessary.

## Video showcase notes

A 60-90 second segment could show:

1. The repo: agent-squad's AgentMatcher prompt picks from four support agents.
2. The policy: "refunds and cancellations are retention conversations, even when the
   customer says billing."
3. The baseline: 11/19 on the frozen holdout; show the failure list (all retention cases
   routed to billing).
4. The suggestion: the diff adds the routing guidelines (read the first bullet aloud).
5. The result: 19/19, p = 0.0052, gate passed; Conntrail recommends the change and never
   applies it automatically.
