# Conntrail

Standalone observability for agentic workflows. Conntrail wraps your agent's
routing decisions, measures how **stable** they are under semantic perturbation
of the input, classifies failures, and ships the records to a collector with a
dashboard — without changing your agent's behavior.

## The idea

Most agent tracing tells you *what* happened. Conntrail tells you *how brittle
the decision was*:

1. Your node runs normally (`trace_node` wraps it; output is unchanged).
2. Conntrail's contrast generator (a cheap LLM, never your agent's model)
   produces three perturbed variants of the input: a **similar** paraphrase, a
   **neutral** urgency-stripped version, and an **opposite** semantic inversion.
3. The analyser re-runs your node with all four inputs and computes
   **normalized Shannon entropy** over the four routing outcomes —
   `0.0` = the route never flips (confident), `1.0` = maximally unstable
   (fragile).
4. A fixed attribution table names which dimension first flipped the route
   (`opposite > neutral > similar`), plus the counterfactual route — "remove
   that dimension and the agent would have taken the *other* path".

Every observation is a `TraceRecord` exported over HTTP to a collector, never
blocking your agent's hot path (`async_mode=True` fires analysis as a
background task). Failures are observed, never swallowed: if your node raises,
Conntrail records an error trace **and re-raises the original exception**.

## Architecture

Four installable units, one repo:

| Package | What it is | Extras |
|---|---|---|
| `conntrail` | The SDK: `trace_node()` / `trace_graph()`, contrast generation, divergence analysis, `HttpExporter` | base (`langchain-core`, `pydantic`, `httpx`) |
| `conntrail_server` | The collector: FastAPI ingest + query API over sqlite | `conntrail[server]` |
| `conntrail_dashboard` | Trace explorer UI: FastAPI + Jinja2 + HTMX (no JS build step) | `conntrail[dashboard]` |
| `conntrail.gepa` | CPE-GEPA optimizer and prompt-improvement suggestions: `dspy.GEPA` with entropy-guided feedback from Conntrail traces | `conntrail[gepa]` |

```
your agent ──trace_node()──► TraceRecord ──HttpExporter──► collector (sqlite)
                                                             ▲
                                    dashboard (HTMX) ────────┘
```

## Install

```bash
pip install -e .                    # SDK only
pip install -e ".[server,dashboard,gepa,dev]"   # everything + test tooling
```

Python ≥ 3.11.

## Quickstart

### 1. Trace a node

`trace_node()` works on any dict-in/dict-out function — a LangGraph node, or
anything else:

```python
from conntrail import ConntrailConfig, trace_node
from conntrail.exporters.http import HttpExporter

config = ConntrailConfig(
    contrast_model="openrouter/deepseek/deepseek-v4.1-flash",  # cheap model for contrast
    exporter=HttpExporter("http://localhost:8000", api_key="..."),
    sample_rate=1.0,          # trace every call (0.1–0.2 for prod)
    async_mode=True,          # never block the hot path
)

@trace_node(config=config, input_key="message", route_key="route")
async def my_router_node(state: dict) -> dict:
    ...
    return {**state, "route": route}
```

For a whole compiled LangGraph graph in one call:

```python
from conntrail import trace_graph

graph = trace_graph(compiled_graph, config=config)   # LangGraph-specific adapter
```

Stability labels: entropy `< 0.25` → **confident**, `0.25–0.60` → **boundary**,
`> 0.60` → **fragile** (fires `on_alert` above `entropy_alert_threshold`).

### 2. Run the collector

```bash
export COLLECTOR_API_KEY=change-me          # static X-API-Key gate (401 without it)
export COLLECTOR_DB_PATH=conntrail_traces.sqlite3
uvicorn conntrail_server.app:create_app --factory --port 8000
```

Endpoints: `POST /v1/traces` (ingest), `GET /v1/traces` (filter by `node_id`,
`stability`, `status`, `failure_category`, `since`/`until`, paginated),
`GET /v1/traces/{id}` (full record), `GET /v1/cost-summary` (per-node token /
cost / cache-hit aggregates + cross-node shared instruction blocks),
`GET /healthz`. Leaving `COLLECTOR_API_KEY` unset runs unauthenticated with a
loud startup warning — dev convenience only.

### 3. Run the dashboard

```bash
export COLLECTOR_URL=http://localhost:8000
export COLLECTOR_API_KEY=change-me
uvicorn conntrail_dashboard.app:create_app --factory --port 8001
```

Pages: trace list (filterable, HTMX partial swaps), per-trace detail
(contrasts, entropy, attribution, counterfactual, cost telemetry + findings),
failure view (grouped by category), a per-node **cost view** (tokens, cache
hit ratio, estimated cost, shared instruction blocks), and a before/after
CPE-GEPA panel — it groups a run's attempts by prompt candidate and compares
the **seed prompt** against the **best candidate** (highest mean task
accuracy, cheaper on ties) on accuracy, stability, per-attempt tokens and
cost, with a full candidate table showing the trade-off.

### 4. Or just docker compose it

```bash
cp .env.example .env   # fill in COLLECTOR_API_KEY, host ports
docker compose -f deploy/docker-compose.yml --env-file .env up --build
```

Collector (sqlite on a mounted volume, survives restarts) + dashboard, both
healthchecked.

## Demo (one command)

The website at **https://conntrail.ibzie.dev** is storyboard-first: four
failure stories told frame by frame from the user's side and the PM's side,
plus a bring-your-own-key live demo where a visitor configures an agent
blueprint (or picks a preset) and runs the real SDK on one message. The website
and live demo service live on the separate `demo` branch so the SDK repo stays
focused; the live page also has an explicit frozen-fixture example.

`demo.sh` brings up the collector + dashboard, traces a real external agent
(the [Sequence-game tournament](examples/sequence/), used read-only), and
runs the weak-seed GEPA comparison:

```bash
export OPENROUTER_API_KEY=...    # real token + dollar telemetry
./demo.sh all
```

It prints the dashboard URLs — the **Cost** view (per-node tokens, cache-hit
ratio, estimated cost, shared instruction blocks), per-trace detail (stability
plus cost findings), and the **Before/After** panel for the GEPA run. Commands:
`services`, `stop`, `reset`, `trace`, `gepa`, `all`, `urls`. Without an
OpenRouter key it falls back to a local OpenAI-compatible server
(`LOCAL_LLM_URL`).

## Failure classification

Every ingested trace is classified server-side from signals the SDK already
produces — no invented categories:

| Category | Signal |
|---|---|
| `exception` | `status="error"`, any uncaught exception from the node |
| `retry_loop` | the analyser's rate-limit retry loop was exhausted (`RetryExhaustedError`) |
| `timeout` | async node exceeded `ConntrailConfig.timeout_seconds` |
| `malformed_output` | `status="ok"` but no route signal found in the output (`original_route == "unknown"`) |
| `none` | a normal, resolved-route success |

## Cost telemetry

Alongside stability, every trace records what the node *cost* (on by default,
`capture_cost=True`): wall-clock latency, the node's internal LLM token usage
observed via a LangChain callback handler (input/output/**cache-read**/cache-
write tokens, per model — best-effort: it sees calls made through LangChain
clients, so non-LangChain nodes report no usage), and **Conntrail's own
analysis overhead** (the 4 re-runs + contrast call — the observer's bill is
measured too, so `sample_rate` can be tuned from data).

`cost_usd` figures come from a built-in price table (longest-prefix match,
`local/*` = free, `CONNTRAIL_PRICE_OVERRIDES` env or
`ConntrailConfig.model_prices` for corrections — prices drift, treat every
figure as an estimate).

Each trace also carries derived **cost findings** (same
derived-not-invented philosophy as the failure classifier):

| Dimension | Answers |
|---|---|
| `cache_efficiency` | is the right stuff being cached? (hit rate, wasted cache writes, missing `cache_control` on Anthropic, sub-threshold prompts) |
| `prompt_size` | are prompts unnecessarily large? (per-call token anomalies, static-instruction dominance) |
| `repeated_instructions` | are identical instruction blocks re-sent across the node's calls without being cache-served? |
| `output_discipline` | are output tokens held to a standard? (verbose free-form output for label-like routes, `malformed_output`/`retry_loop` wasted-token accounting) |
| `observer_overhead` | what Conntrail's own analysis cost for this trace |

Findings recommend, never mutate — research shows naive compression can
crater accuracy (LLMLingua-2 destroys tool schemas; documented cases of 32% →
8% accuracy at 50% token reduction), so the human — or the GEPA reflection
LM — decides what to act on.

The collector aggregates all of this at `GET /v1/cost-summary`, and the
dashboard's **Cost** page shows per-node tokens / cache hit ratio / cost /
latency / warnings, plus **shared instruction blocks across nodes** (the same
instruction fingerprint sent by multiple nodes — the shared cached-prefix
candidate). Trace detail pages show per-trace usage, overhead, and findings.

### Cost in the CPE-GEPA loop

The optimizer scores cost alongside stability and task accuracy:

- `score = task_score − cost_weight × (tokens / baseline_tokens − 1)` — the
  seed prompt pays no penalty, cheaper candidates are rewarded. Default
  `cost_weight=0.1` (`--cost-weight 0` disables). The attempt's
  `scalar_score` stays the *raw* task score for honest reporting.
- `objective_scores={"cost": −tokens}` is also emitted for gepa's native
  per-objective Pareto tracking.
- The feedback text (the only channel the reflection LM reads) reports the
  candidate's tokens/cost and standing cost guidance — concise instructions,
  byte-stable prefixes for caching, schema-constrained outputs. Approach
  validated by CROP (arXiv:2604.14214).

## LLM providers

Contrast generation (and the GEPA student/reflection LMs) resolve through
`conntrail.utils.providers.get_chat_model()` — provider inferred from the
model-name prefix (`claude-*`, `gpt-*`, `gemini-*`, `llama-*`/Groq, …),
falling back to the first available API key. Cloud keys: `GROQ_API_KEY`,
`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GOOGLE_API_KEY` (or `GEMINI_API_KEY`),
`OPENROUTER_API_KEY`.

**Local servers** (Unsloth Studio, Ollama, llama.cpp, vLLM — anything
OpenAI-compatible): pass `model="local/<name>"` and configure via env:

```
LOCAL_LLM_URL=http://127.0.0.1:8888/v1
LOCAL_MODEL_NAME=unsloth/gemma-4-12b-it-GGUF
LOCAL_AUTH_MODE=none | api_key | jwt     # jwt = Unsloth Studio username/password exchange
LOCAL_USERNAME=...  LOCAL_PASSWORD=...
```

Cost telemetry works across all of these: Anthropic/Gemini/Groq report token
usage natively; OpenAI, OpenRouter, and the OpenAI-compatible local servers
(Unsloth, Ollama `/v1`, llama.cpp, vLLM) get `stream_usage=True` requested
explicitly, since langchain-openai only auto-enables usage reporting for the
default api.openai.com base URL. In JWT mode the token is re-exchanged on
every call (a server restart never produces stale-401 failures) and
chain-of-thought is disabled so small token budgets aren't consumed by
reasoning. See `.env.example` for every variable.

## CPE-GEPA (prompt optimization from traces)

`examples/gepa/run_live.py` runs a real `dspy.GEPA` optimization whose feedback
function scores each prompt candidate by the routing entropy of its Conntrail
traces (`CPEGEPAOptimizer`). Attempts are POSTed to the collector's
`/v1/gepa-attempts` as they're scored; the dashboard's before/after panel
groups them by prompt candidate and compares the seed prompt against the best
candidate.

By default it holds out `--holdout` examples as a valset and reports
**held-out accuracy** — a 1.0 on the examples GEPA optimized on is train-fit,
not generalization (set `--holdout 0` to reuse the trainset, e.g. for the old
behavior). `--weak-seed` starts from a deliberately poor prompt so the loop has
something to fix.

Two student tasks ship in the example:

- `--task classification` (default) — four-way category routing. Strong models
  saturate it regardless of the prompt, so there is little to optimize.
- `--task policy` — rule-following resolution (refund/replacement/store_credit/
  return_label/escalate/no_action) driven by a specific policy. Instruction
  quality materially moves accuracy, so GEPA has real headroom (observed
  held-out ~0.25–0.8 → ~0.4–0.9 depending on the split).

The feedback function names the expected label for wrong predictions
(`CPEFeedbackFunction(output_field=...)`) — without that corrective signal the
reflection LM only sees stability/entropy advice and cannot learn the rules.
Keep `--sample-rate 1.0` when scoring cost: a traced rollout makes ~6 LLM calls
vs 1 untraced, so a lower rate turns the token cost into tracing noise.

```bash
python examples/gepa/run_live.py --task policy --weak-seed --holdout 8 \
    --num-examples 30 --max-metric-calls 24 --sample-rate 1.0 \
    --student-model openrouter/deepseek/deepseek-v4.1-flash \
    --reflection-model openrouter/deepseek/deepseek-v4.1-flash \
    --collector-url http://localhost:8000
```

Note: any accuracy delta this run prints is what *this run* measured. It has
no relation to numbers from other codebases or bespoke loops.

### Prompt-improvement suggestions (supported, opt-in)

**Support status:** supported opt-in path, human-reviewed. Suggestions are artifacts and never auto-applied. See [`docs/GEPA.md`](docs/GEPA.md) for the full support guide: providers, adapter `last_usage` telemetry, cost scoring, gate semantics, schema v1 + manifest, limitations, and troubleshooting.

`PromptSuggestionPipeline` / `suggest_prompt` extend the existing GEPA path
with a reviewable suggestion for one prompt target. A `PromptTarget` holds the
baseline instructions and optional constraints (`max_chars`, `max_growth`,
`protected` literal phrases); a `PromptAdapter` runs your existing agent with
candidate instructions and receives the pipeline's `ConntrailConfig` so traces
flow into the same CPE feedback. Adapters may optionally report rollout
telemetry via `PromptAdapter.last_usage` (`input_tokens`, `output_tokens`,
`cached_input_tokens`, `cost_usd`, `latency_ms`), which the pipeline stamps onto
attempts so cost weighting works for non-LangChain agents. The pipeline reuses
`CPEGEPAOptimizer` and `dspy.GEPA`, then checks the GEPA-selected prompt against a frozen holdout
split that is never passed to the optimizer: a suggestion is `recommended`
only when the prompt changed, constraints pass, the mean holdout score
improves, a paired sign-flip permutation test reaches `p < alpha` (default
0.05), and there are at least `min_holdout` (default 5) cases. Otherwise it is
`rejected` or `no_change`. The `PromptSuggestion` artifact contains the
candidate prompt, unified diff, deterministic evidence-based rationale,
before/after attempt metrics, constraint results, gate details, `schema_version`
(`"1"`) and a deterministic `manifest` (split sizes/digests, gate/budget
settings, reflection model). It never writes the target file or auto-applies
changes.

`conntrail[gepa]` requires DSPy 3.5+ and builds its LMs on DSPy's native
`lm15` engine (`engine="lm15"`), so LiteLLM is not required for the built-in
OpenRouter, Anthropic or local OpenAI-compatible paths. It also includes
`langchain-openai` for the default OpenRouter contrast transport (and local
OpenAI-compatible servers); install the matching provider extra or
`conntrail[all-providers]` if you switch contrast generation to another
provider. If you need a provider or option only LiteLLM's compatibility engine
supports, install `dspy[litellm]` separately.

The example harness wires the policy task's prompt file through a
`PolicyPromptAdapter`; run it with the CLI (exit codes: 0 recommended, 1
rejected/no_change, 2 invalid input or error):

```bash
PYTHONPATH=. conntrail suggest --harness examples.gepa.suggest_policy:build_task \
    --out conntrail-suggestion.json --diff-out conntrail-suggestion.diff \
    --collector-url http://localhost:8000
```

With `--collector-url`, attempts POST to `/v1/gepa-attempts` and the
suggestion POSTs to `/v1/gepa-suggestions` under the same `run_id`; the
dashboard's `/before-after` page shows a Suggested improvement panel above the
seed/best cards (and still renders suggestion-only runs). `examples/gepa/run_live.py`
remains unchanged for the raw optimization path.

## External trials

Pre-release checks on real open-source agent projects. Each trial runs the repo's own
agent code, wraps its routing decision in a Conntrail `NodeInterceptor`, and judges the
suggested prompt with `PromptSuggestionPipeline` on a frozen holdout it never shows to
`dspy.GEPA`. Full artifacts, datasets, and reproduction harnesses live in
[`docs/trials/`](docs/trials/README.md).

| Project | Target / student | `M1` Holdout | `M2` Delta | `M3` Gate p | `M4` Status | `M5` Fixed / regressed | `M6` Trial cost | `M7` Cost / fixed | `M8` Points / $1 | Report |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---|
| [`2FastLabs/agent-squad`](https://github.com/2FastLabs/agent-squad) | AgentMatcher classifier prompt | 11/19 -> 19/19 | +42.1 pp | 0.0052 | `recommended` | 8 / 0 | n/a† | n/a† | n/a† | [report](docs/trials/2026-12-23-agent-squad/README.md) |
| [`2FastLabs/agent-squad`](https://github.com/2FastLabs/agent-squad) | Same, native `lm15` rerun (no LiteLLM) | 11/19 -> 18/19 | +36.8 pp | 0.0087 | `recommended` | 7 / 0 | n/a† | n/a† | n/a† | [report](docs/trials/2026-12-23-agent-squad/README.md) |
| [`openai/openai-cs-agents-demo`](https://github.com/openai/openai-cs-agents-demo) | Triage Agent prompt — DeepSeek V4.1 Flash student | 17/24 -> 24/24 | +29.2 pp | 0.0089 | `recommended` | 7 / 0 | $0.0466 | $0.00666 | 625.8 | [report](docs/trials/2026-12-23-openai-agents-demo/README.md) |
| [`openai/openai-cs-agents-demo`](https://github.com/openai/openai-cs-agents-demo) | Triage Agent prompt — GPT-4o-mini student | 21/24 -> 24/24 | +12.5 pp | 0.1250 | `rejected`* | 3 / 0 | $0.0396 | $0.01321 | 315.5 | [report](docs/trials/2026-12-23-openai-agents-demo/README.md) |

**Metric key (Conntrail context)**

- `M1` **Holdout accuracy** — correct routing decisions on the frozen holdout split
  (`baseline -> suggested`). The holdout is never passed to `dspy.GEPA`; it only feeds the
  final suggestion gate.
- `M2` **Holdout delta** — suggested mean holdout score minus baseline mean, in percentage
  points.
- `M3` **Gate p** — one-sided paired sign-flip permutation p-value on the frozen holdout
  (`alpha=0.05`, `min_holdout=5`). A suggestion needs a positive delta and `p < alpha`.
- `M4` **Status** — `PromptSuggestionPipeline` decision: `recommended`, `rejected`, or
  `no_change`. Recommendations are reviewable artifacts and are never auto-applied.
- `M5` **Fixed / regressed** — holdout cases corrected / broken by the suggested prompt
  relative to the baseline prompt.
- `M6` **Trial cost** — estimated OpenRouter USD for all model roles in the trial
  (student routing + contrast/analysis + GEPA reflection), derived from token usage and
  list prices.
- `M7` **Cost / fixed** — trial cost divided by the number of holdout cases fixed; lower is
  better.
- `M8` **Points / $1** — holdout improvement in percentage points per $1 of trial cost;
  higher is better.

*`openai/openai-cs-agents-demo` GPT-4o-mini arm: the suggested prompt reached 24/24 with
zero regressions, but the baseline already scored 21/24, so only 3 holdout errors existed
to fix and the exact one-sided sign-flip permutation test cannot reach `p < 0.05` at
`n=24` (minimum p = 0.125). The gate rejects it as not significant. The OpenAI demo A/B used a matched
48-metric-call budget; see the report for the 24-call pilot note and cost breakdown.
† Cost telemetry was not captured in the agent-squad trials.

## Testing

```bash
pytest tests/unit -m "not integration"        # pure unit, no LLM, ~3s
pytest tests/integration -m "integration"     # live-LLM round trips
ruff check .
```

Integration tests run against either a cloud key or the local server —
see **docs/TESTING.md** for the full test plan, the local-LLM rig, and
verified results.

## Repo layout

```
src/conntrail/            SDK: interceptor, analyser, contrast, record, wrap, cost, cost_analyzer, exporters, gepa/
src/conntrail_server/     collector: routes (ingest/query/gepa/cost), store, classifier, auth, migrations/
src/conntrail_dashboard/  dashboard: routes, client, templates/, static/
examples/gepa/            customer-support student + trainset + live GEPA run script
examples/sequence/        external-agent tracing harness (Sequence-game tournament, read-only)
demo.sh                   one-command demo runner (services + trace + GEPA)
deploy/                   Dockerfile.server, Dockerfile.dashboard, docker-compose.yml
docs/                     trials/ (external trials index + artifacts), EPICS.md, TESTING.md
tests/                    unit/ + integration/ + fixtures/
```

## Status

v1 complete: all six phases of `docs/EPICS.md` are implemented and verified —
tracing core, collector + sqlite store + auth, failure classification,
dashboard, the real CPE-GEPA path, and containerized deploy.
