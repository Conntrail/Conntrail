# GEPA prompt-improvement suggestions

## Support status

**Supported opt-in path, human-reviewed.** Prompt suggestions are reviewable artifacts; they are never auto-applied. The feature requires the optional `conntrail[gepa]` extra. The base SDK, CLI, collector and dashboard work without it.

## Install

```bash
pip install -e ".[gepa]"
```

The `gepa` extra installs `dspy-ai>=3.5.0`, `gepa>=0.1.0`, and `langchain-openai>=0.3.0` (the last is used by the default OpenRouter contrast transport). `dspy` is imported lazily, so `import conntrail`, `conntrail --help`, the base SDK, collector and dashboard do not require `dspy` at runtime.

## Public API

Export from `conntrail.gepa`:

- `CPEGEPAOptimizer` — wraps `dspy.GEPA` and collects prompt attempts from Conntrail traces.
- `CPEFeedbackFunction`, `cpe_feedback` — converts attempts into GEPA score + natural-language feedback.
- `PromptAttemptRecord`, `TraceCollector` — attempt trace ownership and derived metrics.
- `PromptTarget`, `PromptConstraints`, `PromptAdapter` — the thing being improved, guardrails, and your agent runner.
- `PromptSuggestion`, `SUGGESTION_SCHEMA_VERSION` — versioned, reviewable artifact.
- `PromptSuggestionPipeline`, `SuggestionTask`, `suggest_prompt`, `make_adapter_student` — end-to-end gated suggestion run and CLI harness support.
- `build_run_manifest`, `build_unified_diff`, `constraint_violations`, `paired_permutation_test`, `validate_example_splits` — pure helpers.

## Providers

GEPA examples build DSPy LMs on DSPy 3.5's native `lm15` engine (`engine="lm15"`). LiteLLM is **not required** for the built-in transports:

| Model prefix | Provider | Required env | Native options |
|---|---|---|---|
| `openrouter/<vendor>/<model>` | OpenRouter | `OPENROUTER_API_KEY` | `reasoning_effort="none"` |
| `claude-*` (anything not local/openrouter) | Anthropic | `ANTHROPIC_API_KEY` | — |
| `local/<name>` | OpenAI-compatible local server (Unsloth/Ollama/llama.cpp/vLLM) | `LOCAL_LLM_URL`; auth via `LOCAL_AUTH_MODE=none|api_key|jwt` | `model_type="chat"`, plus `reasoning_effort="none"` in JWT mode |

`examples/gepa/run_live.py::make_lm` sets `cache=False` so every call reports real token usage (DSPy's response cache returns empty usage on cache hits). If you need a provider/option only LiteLLM's compatibility engine supports, install `dspy[litellm]` separately.

The contrast model used during tracing is resolved separately by `conntrail.utils.providers.get_chat_model()` (see `README.md` LLM providers). For OpenRouter/local contrast, `langchain-openai` is included in `conntrail[gepa]`; other contrast providers need their matching extra.

## Adapter contract (`PromptAdapter`)

A `PromptAdapter` tells the pipeline how to run your existing agent with candidate instructions:

```python
from conntrail import ConntrailConfig
from conntrail.gepa import PromptAdapter
from conntrail.interceptor import NodeInterceptor

class MyAdapter(PromptAdapter):
    input_keys = ("message",)
    output_field = "route"

    def __init__(self):
        self.last_usage = None

    def run(self, instructions, inputs, config: ConntrailConfig):
        self.last_usage = None
        async def decision(state):
            # Run your real agent with `instructions`; wrap with NodeInterceptor
            # so traces reach the pipeline's on_alert collector.
            return {"message": state["message"], "route": decide(state["message"], instructions)}
        interceptor = NodeInterceptor(
            decision,
            node_id="my_router",
            config=config,
            input_key="message",
            route_key="route",
        )
        state = asyncio.run(interceptor({"message": inputs["message"]}))
        # Optional rollout telemetry; all keys are optional.
        self.last_usage = {
            "input_tokens": 120,
            "output_tokens": 8,
            "cached_input_tokens": 80,
            "cost_usd": 0.0002,
            "latency_ms": 420.0,
        }
        return {"route": state["route"]}

    def metric(self, gold, output) -> float:
        return 1.0 if output.get("route") == gold.get("route") else 0.0
```

`PromptAdapter.last_usage` is optional. Adapters should reset it to `None` at the start of `run` and set it only on success. Recognized keys: `input_tokens`, `output_tokens`, `cached_input_tokens`, `cost_usd`, `latency_ms`. The pipeline ignores booleans, non-finite values and unknown keys; token fields are copied onto the completed attempt only when at least one token key is present (missing token keys default to `0`), while `cost_usd` and `latency_ms` are copied independently. This lets cost scoring work for non-LangChain agents (OpenAI SDK, Agents SDK, raw HTTP) whose calls are invisible to Conntrail's LangChain callback.

If your agent is already instrumented with `NodeInterceptor`/`trace_node`, `PromptSuggestionPipeline` forces synchronous full tracing (`async_mode=False`, `entropy_alert_threshold=0.0`, `sample_rate=1.0`) so traces are captured before GEPA feedback. A run without traces still completes, but feedback cannot use CPE entropy and says so in the rationale.

## Cost scoring

Attempt-level cost uses token counts (`input_tokens + output_tokens`, or explicit `cost_usd` for display):

```
score = task_score - cost_weight * (attempt_tokens / baseline_tokens - 1)
```

- baseline is the first attempt; the seed pays no penalty and a 2x-token candidate loses `cost_weight` (default `0.1`; CLI `--cost-weight 0` disables folding).
- `PromptAttemptRecord.scalar_score` stores the **raw task score** for honest reporting; only the returned `dspy.Prediction` score is cost-adjusted.
- `objective_scores={"cost": -tokens}` is emitted for GEPA's Pareto tracking when usage exists.
- When no token usage is reported, cost folding is skipped and feedback omits cost guidance.
- Cost figures are estimates from `conntrail.cost`'s price table and `CONNTRAIL_PRICE_OVERRIDES`, not invoices.

## Holdout gate and statuses

`PromptSuggestionPipeline` splits examples into `trainset`, `valset` and `holdout`; `trainset`/`valset` go to `CPEGEPAOptimizer`/`dspy.GEPA`, while `holdout` is never passed to the optimizer. Duplicate or overlapping inputs fail validation before model calls.

After GEPA selects a candidate, the pipeline changes:
1. Evaluates baseline and candidate prompts on the frozen holdout using a no-trace config.
2. Runs a one-sided paired sign-flip permutation test over paired scores (`alpha` default `0.05`; exact enumeration for `n <= 14`, deterministic 10,000-trial Monte Carlo for `n > 14`).
3. Applies constraints (`max_chars`, `max_growth`, `protected` literal phrases, `allow_empty`).
4. Fails closed with status:
   - `no_change` — candidate equals baseline (gate passed `False`, reason "candidate is unchanged from baseline");
   - `rejected` — changed prompt fails constraints, `n < min_holdout`, `delta <= 0`, or `p >= alpha` (all reasons collected);
   - `recommended` — changed prompt passes all constraints, `n >= min_holdout`, `delta > 0`, and `p < alpha`.

Holdout power matters: with small `n`, even a perfect candidate can fail significance. For example, changing 3 errors in a 24-example holdout yields minimum exact p `1/8 = 0.125`, so the gate rejects it as not significant. Use enough holdout cases and baseline headroom.

## Schema v1 + manifest

`PromptSuggestion.schema_version` is `"1"`. Every suggestion artifact also carries a deterministic, secret-free `manifest`:

- `schema_version`, `conntrail_version`
- `target_name`, `input_keys`, `output_field`
- `split_sizes` (`trainset`, `valset`, `holdout`)
- `split_sha256` — SHA-256 of each split's canonical JSON (sorted keys, compact separators, order preserved)
- `constraints` settings and `gate` settings (`alpha`, `min_holdout`)
- `cost_weight`
- `budget` — JSON-safe subset of `gepa_kwargs` (`max_metric_calls`, `max_full_evals`, `auto`, `num_threads`, `reflection_minibatch_size`, `use_merge`, `skip_perfect_score`) when present
- `reflection_model` — model string from `reflection_lm.model`, or `None`

Collector migration `0006_suggestion_provenance.sql` persists `schema_version` and `manifest` on `gepa_suggestions`; older payloads default to `"1"`/`{}` and still load. The dashboard `/before-after` suggestion panel renders `schema v1` and a compact manifest line (split sizes, short digests, reflection model, budget).

## Review workflow (no auto-apply)

1. Run a harness with `conntrail suggest` (or call `PromptSuggestionPipeline` directly).
2. Inspect `suggestion.json` and `suggestion.diff`; verify status, rationale, holdout metrics, gate reasons, constraints and manifest.
3. Apply the diff yourself if you accept it; commit/review through your normal process.
4. Nothing in the library, CLI, harness, collector or dashboard writes your target prompt file or mutates your agent. Collector persistence is optional (`--collector-url`) and failures only log a warning while local JSON/diff are still written.

## Limitations

- Offline, single-target optimization only; no multi-prompt joint optimization, no runtime hot-swapping, no synthetic dataset generation/session mining.
- Scores and suggestions depend on the holdout/dataset quality and model behavior; LLM runs are nondeterministic and budget-sensitive.
- Cost telemetry is best effort: only adapters/harnesses that report `last_usage` or LangChain-observed calls provide cost data; otherwise `cost_weight` has no effect.
- Route extraction during tracing is heuristic unless `route_key` is supplied; CPE feedback needs Conntrail traces for entropy advice.
- `dspy` is an optional heavy dependency behind `conntrail[gepa]`; provider coverage in `make_lm` is OpenRouter, Anthropic and local OpenAI-compatible servers via `lm15`.
- `PromptAdapter` is a duck-typed protocol (not a runtime-checkable `typing.Protocol`).
- Current package version is `0.1.0` (Alpha classifier); graduation applies to the GEPA feature status, not the whole package.

## Runnable example

The policy example creates a deliberately weak seed prompt and splits `POLICY_TRAINSET` deterministically:

```bash
PYTHONPATH=. conntrail suggest --harness examples.gepa.suggest_policy:build_task \
  --out suggestion.json --diff-out suggestion.diff \
  --max-metric-calls 24 \
  --collector-url http://localhost:8000
```

Exit codes: `0` recommended, `1` rejected/no_change, `2` invalid input/harness/pipeline error. With `--collector-url`, attempts POST to `/v1/gepa-attempts` and the suggestion POSTs to `/v1/gepa-suggestions` under one `run_id`; view `/before-after?run_id=<run_id>` in the dashboard. `/before-after` also auto-loads the latest of the 5 most recent runs (via `GET /v1/gepa-runs`) and shows English process titles for each.

For the raw optimizer without suggestions:

```bash
python examples/gepa/run_live.py --task policy --weak-seed --holdout 8 \
  --num-examples 30 --max-metric-calls 24 --sample-rate 1.0 \
  --student-model openrouter/deepseek/deepseek-v4.1-flash \
  --reflection-model openrouter/deepseek/deepseek-v4.1-flash
```

External trial datasets/artifacts live in [`docs/trials/`](trials/README.md).

## Troubleshooting

- **`ImportError: dspy-ai is required`** — install `conntrail[gepa]` in the environment running the optimizer.
- **`analysis failed ... No module named 'langchain_openai'`** — the contrast transport needs the OpenAI-compatible client; install `conntrail[gepa]` (includes `langchain-openai`) or the matching provider extra.
- **Attempts show null entropy / no traces** — ensure your adapter passes the provided `ConntrailConfig` to `NodeInterceptor`/`trace_node` and runs under synchronous collection; the pipeline force-enables `sample_rate=1.0`, `async_mode=False`, `entropy_alert_threshold=0.0`.
- **`RuntimeError: GEPA returned an optimized program without predictor instructions`** — the optimizer returned a malformed student; check `dspy`/GEPA compatibility and that the student exposes `.predictor.signature.instructions`.
- **`rejected` with `not significant`** — holdout p-value did not clear `alpha`; add holdout examples/headroom or inspect whether the baseline is already near-perfect.
- **`cost_weight` has no effect** — no attempt usage data was reported; set `adapter.last_usage` (or use a LangChain-observed student) and keep `sample_rate=1.0`.
- **Missing provider key** — `make_lm` raises `RuntimeError` naming `OPENROUTER_API_KEY` / `ANTHROPIC_API_KEY`; local models use `LOCAL_LLM_URL`/`LOCAL_AUTH_MODE`.
- **Smoke-test a configured provider** — set `CONNTRAIL_GEPA_SMOKE_MODEL` (e.g. `openrouter/deepseek/deepseek-v4.1-flash` or `local/<name>`) and run:
  `pytest tests/integration/test_gepa_provider_smoke.py -m integration -q`.
