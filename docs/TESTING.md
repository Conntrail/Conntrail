# Conntrail — Test Plan & Verified Results

How to test Conntrail end to end: the automated suite, the live-LLM rig, and
the by-hand verification steps the unit suite can't cover (dashboard, GEPA
live run, containers). The "verified" column reflects the last full executed
run of this plan (see §6).

## 1. Automated suite

| Layer | Command | What it covers |
|---|---|---|
| Pure unit | `pytest tests/unit -m "not integration"` (~3 s, no LLM) | parsing edge cases, entropy math, interceptor behavior (incl. F6's record-and-re-raise), store/CRUD, classifier, auth gate, HttpExporter retry logic, dashboard routes vs a mocked collector, GEPA modules with `dspy` mocked (plus a real-dspy adapter-trace probe), GEPA suggestion primitives/pipeline gate, adapter `last_usage`/cost scoring, schema v1 + manifest, suggestion store/routes/client, dashboard suggestion panel, `conntrail suggest` CLI, cost telemetry (usage extraction from Anthropic/OpenAI metadata shapes, price table + overrides, the LangChain callback capture — incl. an end-to-end test through a real fake chat model — cost findings, cost-summary aggregation), public API/lazy-import contract, scripted real-DSPy recommendation contract, artifact→collector→dashboard E2E |
| Live contrast (optional, F3) | `pytest tests/unit/test_contrast.py -m integration` | `ContrastGenerator.generate()` against a real LLM on fixture inputs |
| Integration | `pytest tests/integration -m "integration or slow"` | F7: `trace_graph` doesn't alter graph output with a live pipeline; T6: full `trace_node → HttpExporter → uvicorn collector → sqlite → query API` round trip (happy + error paths); G2: a real small `CPEGEPAOptimizer.compile()` producing ≥2 attempts with real traces; suggestion live run (skips without keys; asserts prompt file unchanged + schema/manifest + gate consistency); provider smoke via `CONNTRAIL_GEPA_SMOKE_MODEL` |
| Lint | `ruff check .` | style + import hygiene |

Markers: `integration` (needs a live LLM), `slow` (> 10 s). Both are registered
in `pyproject.toml` and `tests/conftest.py`.

GEPA graduation contract tests:

```bash
pytest tests/unit/test_gepa_public_api.py tests/unit/test_gepa_contract_real_dspy.py \
  tests/unit/test_gepa_e2e.py -q
CONNTRAIL_GEPA_SMOKE_MODEL=openrouter/deepseek/deepseek-v4.1-flash \
  pytest tests/integration/test_gepa_provider_smoke.py -m integration -q
```

## 2. The live-LLM rig (cloud or local)

Integration tests need *a* live LLM. Two supported configurations:

**Cloud** — set any of `GROQ_API_KEY` / `ANTHROPIC_API_KEY` / `OPENAI_API_KEY`
in `.env`. Tests use the SDK's default contrast model.

**Local server** (Unsloth Studio, Ollama, llama.cpp, vLLM — anything
OpenAI-compatible). In `.env`:

```
LOCAL_LLM_URL=http://127.0.0.1:8888/v1
LOCAL_MODEL_NAME=unsloth/gemma-4-12b-it-GGUF      # must be an installed model
LOCAL_AUTH_MODE=jwt                               # Unsloth Studio username/password
LOCAL_USERNAME=unsloth
LOCAL_PASSWORD=...

CONNTRAIL_CONTRAST_MODEL=local/unsloth/gemma-4-12b-it-GGUF
CONNTRAIL_GEPA_STUDENT_MODEL=local/unsloth/gemma-4-12b-it-GGUF
CONNTRAIL_GEPA_REFLECTION_MODEL=local/unsloth/gemma-4-12b-it-GGUF
# Optional opt-in provider smoke (use any supported make_lm model string):
CONNTRAIL_GEPA_SMOKE_MODEL=local/unsloth/gemma-4-12b-it-GGUF
```

Notes for the Unsloth Studio rig specifically:

- The server must have the model **loaded** (`POST /v1/load
  {"model_path": "unsloth/gemma-4-12b-it-GGUF"}`; first-ever load also
  downloads the GGUF and can take ~15 min — later loads are ~1 min). List
  installed models with `GET /v1/models`.
- JWT mode disables chain-of-thought (`enable_thinking: false` on the LangChain
  path, native `reasoning_effort="none"` for GEPA's DSPy `lm15` LMs) — this
  gemma build is a reasoning model and will otherwise spend the whole
  `max_tokens` budget thinking and return an empty answer. GEPA's `make_lm`
  uses DSPy's native `lm15` engine; LiteLLM is not required.
- `langchain-openai` must be installed (included in the `dev` extra) — the
  local/OpenAI-compatible provider path needs it.
- Gates: integration tests skip unless a cloud key **or** an explicit
  `LOCAL_LLM_URL` is present (`tests/conftest.py::live_llm_available`).

## 3. Manual verification plan (by hand, per phase)

These are the steps the automated suite can't exercise. Run them in order
against a scratch sqlite file.

**3.1 Collector + auth (T2–T4)** — start the collector with
`COLLECTOR_API_KEY` set; `curl /healthz` → 200; `/v1/traces` without key →
401; wrong key → 401; correct key → 200. Restart with the key unset →
startup warning in the log, requests pass.

**3.2 GEPA live run + persistence (G2/G3)** — with the collector running:

```bash
python examples/gepa/run_live.py --max-metric-calls 8 \
  --collector-url http://127.0.0.1:8000 --collector-api-key <key>
```

Expect: compile completes, ≥2 attempts recorded, a *real* mean entropy
printed (not `None` — `None` means contrast generation failed, usually a
missing/unreachable contrast model), attempts queryable via
`GET /v1/gepa-attempts?run_id=...`. Report the measured accuracy delta as
what this run measured — never the old repo's "+10%" figure.

**3.2b GEPA prompt suggestion + collector/dashboard (suggestions)** — with
the collector running and model keys/rig configured, run the example harness:

```bash
PYTHONPATH=. conntrail suggest --harness examples.gepa.suggest_policy:build_task \
  --out /tmp/conntrail-suggestion.json --diff-out /tmp/conntrail-suggestion.diff \
  --collector-url http://127.0.0.1:8000 --run-id demo-suggest \
  --max-metric-calls 8
```

Expect: exit 0 for `recommended` (or 1 for `rejected`/`no_change`; 2 only for
invalid input/harness/pipeline errors), JSON + diff written locally, and
`examples/gepa/policy_prompt.txt` unchanged (`git diff` empty — suggestions
never auto-apply). JSON includes `schema_version: "1"` and a `manifest`
(split sizes/SHA-256 digests, gate, budget, reflection model). Query
`GET /v1/gepa-suggestions?run_id=demo-suggest` and load
`/before-after?run_id=demo-suggest` in the dashboard: the Suggested
improvement panel shows status, target, escaped diff, rationale, holdout
metrics/p-value, gate/constraint details, schema version and manifest; a
suggestion-only run shows the panel with a note instead of the old
no-recorded-attempts error. An unreachable collector logs a warning and still
leaves the local JSON/diff in place.

**3.3 Dashboard golden path (D1/D2)** — start the dashboard pointed at the
collector; click/filter through: list → filter by stability/failure_category →
per-trace detail (entropy, attribution, counterfactual, contrasts, and for
failed traces error_type/message) → failure view grouped by category →
before/after panel for the run_id from 3.2. HTMX filter swaps return the row
partial only (`HX-Request` header). Unknown trace id → 404 page.

**3.4 External project instrumentation** — wrap a node of a real agent
project with `trace_node()` + `HttpExporter` and confirm real traces land
(see §5 for the Sequence-game harness). Include at least one error path
(node raises → error trace recorded AND exception re-raised to the caller).

**3.5 Containers (O1–O3)** — `docker compose -f deploy/docker-compose.yml
--env-file .env up --build`; both services healthy; auth enforced on the
composed collector; run a small traced function from the host against
`localhost:<COLLECTOR_HOST_PORT>` and see it in the dashboard; `docker
restart` the collector container and confirm the trace survives (sqlite
volume persistence).

**3.6 Cost telemetry (C-series)** — with the collector running and a live
LLM: run a small traced node (LangChain-based for full token capture); confirm
the trace detail page shows input/output/cached tokens, estimated cost,
latency, and analysis overhead; confirm cost findings appear (e.g. missing
`cache_control` on Anthropic, verbose output for a label route); `GET
/v1/cost-summary` aggregates per node and the dashboard **Cost** page renders
(cache hit ratio, shared instruction blocks). For the GEPA run: attempts POST
with `token_usage`/`cost_usd`, the before/after panel shows token/cost deltas,
and `--cost-weight` changes candidate scoring (0 = pure task accuracy).

## 4. Bugs found while verifying (fixed)

- **`tests/integration/test_gepa_live_run.py` was missing entirely** — G2's
  test plan in EPICS.md requires it. Written and passing (see §6).
- **Dashboard container couldn't start** — `conntrail[dashboard]` didn't
  include `uvicorn`, but `Dockerfile.dashboard` runs via uvicorn (`exec:
  "uvicorn": executable file not found`). Added `uvicorn>=0.30.0` to the
  `dashboard` extra.
- **Local/OpenAI-compatible provider path unrunnable in dev** —
  `langchain-openai` wasn't in any extra. Added to `dev`.
- **`examples/gepa/run_live.py` hardcoded Anthropic** and ignored
  `CONNTRAIL_CONTRAST_MODEL` — contrast generation silently failed with
  local-only setups (attempts recorded with `mean entropy: None`). It now
  supports `local/<name>` models for student/reflection/contrast and loads
  `.env`.

## 5. External test-project harness (Sequence game)

The tournament repo (`AI-Agents-Sequence-Game-Tournament`) is used read-only.
Its agent's full board prompt is too large for contrast generation, so the
harness traces the agent's *strategic routing decision*: each real game
position is distilled (via the game's own analysis functions) into a compact
situation summary, the agent's LLM — through the project's own provider
plumbing and its verbatim strategy system prompt — answers which priority it
follows (`win/block/fork/advance/center/disrupt`), and that node is wrapped
in `trace_node()`. Result: Conntrail measures whether the agent's strategic
route flips under perturbed situation descriptions, plus an error-path trace
(node raises mid-decision). The harness is committed at
`examples/sequence/trace_sequence_agent.py` (see its README); it runs the
project-native flavor, a Conntrail-transport flavor with full cost capture,
and the error path. `./demo.sh trace` runs it against the local collector.
`./demo.sh all` additionally runs the weak-seed GEPA comparison.

## 6. Verified results (last full run)

Environment: Python 3.14.7, local Unsloth Studio server with
`unsloth/gemma-4-12b-it-GGUF` (UD-Q4_K_XL) as the only live LLM, RTX 4060.

| Check | Result |
|---|---|
| `ruff check .` | clean |
| Pure unit suite | **309 passed** |
| Live contrast tests (F3) | 6 passed, 1 skipped (see §7) |
| F7 `trace_graph` live | passed |
| T6 collector round trip (happy + error) | passed |
| G2 GEPA live compile | passed (~50 s, ≥2 attempts, real entropy) |
| 3.1 collector auth | 401 / 401 / 200 verified live |
| 3.2 GEPA live run + G3 persistence | 9 attempts, mean entropy 0.281, queryable by run_id |
| 3.3 dashboard golden path | list/filter/detail/failure/before-after all render; HTMX partials; 404 on unknown id |
| 3.4 Sequence-game harness | 3 traced positions (route=center, entropy 0.406 boundary, attribution=semantic intensity, counterfactual=advance) + 1 error trace classified `exception` and re-raised |
| 3.5 containers | both images build; compose healthy; auth enforced; host-traced sample visible in dashboard; sqlite survives `docker restart` |

### GEPA graduation verification (2026-12-23)

Latest executed checks after the GEPA graduation change set (Python 3.14.10, recreated venv with `.[server,dashboard,gepa,dev,openai,anthropic,groq,google]`, OpenRouter key from `.env`):

| Check | Command | Result |
|---|---|---|
| Pure unit suite | `PYTHONPATH=src .venv/bin/python -m pytest tests/unit -m "not integration" -q` | **625 passed, 7 deselected** (main; demo tests live on the `demo` branch) |
| Lint | `.venv/bin/ruff check .` | clean |
| Real-DSPy contract unit tests | `pytest tests/unit/test_gepa_contract_real_dspy.py tests/unit/examples/test_gepa_make_lm.py -q` | 8 passed |
| Provider smoke (OpenRouter) | `CONNTRAIL_GEPA_SMOKE_MODEL=openrouter/deepseek/deepseek-v4.1-flash pytest tests/integration/test_gepa_provider_smoke.py -m integration -q` | 1 passed (2.23 s) |
| Live suggestion integration | `pytest tests/integration/test_gepa_suggestions_live.py -m "integration or slow" -q` | 1 skipped — `tests/conftest.py::live_llm_available()` recognizes GROQ/ANTHROPIC/OPENAI keys or explicit `LOCAL_LLM_URL`, not OpenRouter-only `.env`; provider smoke above exercised the OpenRouter `lm15` path |

Graduation checklist:
- GEPA copy on the site/README/docs contains no "Experimental" labels (the static copy guard lives with the site on the `demo` branch; footer link to `trials.html` retained).
- `examples/gepa/policy_prompt.txt` unchanged (no auto-apply; tested in live integration body).
- `docs/GEPA.md` has support status, public API, provider matrix, adapter `last_usage` contract, cost scoring, gate/statuses, schema v1 + manifest, review workflow and limitations; README links it with the support status line.
- Pre-graduation trial artifacts load via `PromptSuggestion.from_dict` with `schema_version="1"`, `manifest={}` (`test_existing_trial_artifacts_load_with_defaults`).

## 7. Known limitations

- **Degenerate inputs on small local models** — the contrast fixture `"x"`
  (single character) makes gemma-4-12b ask for clarification instead of
  emitting JSON; cloud models comply. Skipped locally with an explicit
  reason; not a Conntrail defect (the parse failure path itself is unit-tested).
- **dspy + JWT** — dspy LMs hold one token for the whole run; a
  sufficiently-long GEPA run against Unsloth Studio could outlive the token
  TTL (the LangChain path re-authenticates per call, dspy can't). Small
  correctness runs are unaffected.
- **Failure-view counts** are sampled (`limit`-based, no count endpoint) —
  exact up to 1000 rows per category.
- **`timeout_seconds`** is enforced for async node functions only (a sync
  node_fn can't be cancelled by `asyncio.wait_for`).
