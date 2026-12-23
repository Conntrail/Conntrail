# GEPA Graduation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Graduate CPE-GEPA prompt suggestions from "experimental" to supported (opt-in, human-reviewed) by adding adapter cost telemetry, versioned suggestion provenance, stronger end-to-end contract tests, provider hardening, a support guide, and a consistent website/README label flip.

**Architecture:** `PromptAdapter` gains an optional `last_usage` telemetry contract that the suggestion pipeline stamps onto `PromptAttemptRecord`, making `cost_weight` and feedback cost guidance work without LangChain. Suggestion artifacts gain `schema_version="1"` and a deterministic `manifest` (split digests, gate settings, budget, model name), persisted in a new `0006` collector migration and rendered by the dashboard. Scripted real-DSPy + collector/dashboard E2E tests pin the full contract; docs and site copy are updated last.

**Tech Stack:** Python 3.11+, DSPy 3.5 native `lm15` engine (`conntrail[gepa]` optional extra), FastAPI/Pydantic, sqlite migrations, Jinja2 dashboard, static HTML/CSS site, pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-12-23-gepa-graduation-design.md`

## Global Constraints

- `dspy` stays optional and lazily imported; base `import conntrail`, CLI, collector and dashboard must work without `conntrail[gepa]` installed.
- No auto-apply: never write target prompt files, mutate user agents, commit, open PRs, or deploy from the library/CLI/harness.
- Keep existing public names and call signatures backward compatible; `PromptSuggestion.from_dict` must accept pre-graduation artifacts missing `schema_version` / `manifest`.
- No secrets in artifacts/manifests: manifest contains only names, sizes, SHA-256 digests, numeric gate/budget settings, and model name strings.
- Never edit applied migrations; add `0006_suggestion_provenance.sql` only.
- Gate math/status semantics unchanged: `recommended` only when candidate changed, constraints pass, `delta > 0`, `p < alpha`, `n >= min_holdout`; statuses are exactly `recommended`, `rejected`, `no_change`.
- Package-level `Development Status :: 3 - Alpha` stays unchanged; only GEPA-specific labels move from "Experimental" to "Opt-in / supported opt-in, human-reviewed".
- Website label copy is exact per the spec; keep GEPA out of the main pitch/pricing/demo flow and keep one footer link (`trials.html`).
- `ruff check .` stays clean and the pure unit suite must pass without API keys.

## Review Focus

- A non-LangChain adapter that reports `cost_usd` only (no tokens), or partial malformed `last_usage` values, must not crash and must leave missing fields as `None`; numeric conversion must ignore booleans and non-finite values.
- Legacy suggestion payloads missing `schema_version` / `manifest` must load through library, collector ingest, and dashboard without 422s or template errors.
- A malformed optimizer result (no `predictor.signature.instructions`) must raise a clear `RuntimeError`, never leak `AttributeError`, and must not fire `on_suggestion`.
- Manifest digesting must be deterministic across dict key order and must not mutate or reorder caller examples.
- `make_lm` must never import `litellm`; missing provider keys must produce clear `RuntimeError`s.

---

### Task 1: Adapter usage/cost reporting contract

**Files:**
- Modify: `src/conntrail/gepa/suggestions.py`
- Modify: `src/conntrail/gepa/pipeline.py`
- Modify: `examples/gepa/suggest_policy.py`
- Test: `tests/unit/test_gepa_adapter_predict.py`, `tests/unit/test_gepa_pipeline.py`, `tests/unit/examples/test_suggest_policy.py`

**Interfaces:**
- Consumes: existing `PromptAdapter`, `PromptAttemptRecord`, `make_adapter_student`, `ConntrailConfig`.
- Produces:
  - `PromptAdapter.last_usage: dict[str, Any] | None = None` (class default and documented shape; keys `input_tokens`, `output_tokens`, `cached_input_tokens`, `cost_usd`, `latency_ms`, all optional).
  - `_record_adapter_usage(attempt: PromptAttemptRecord, adapter: PromptAdapter) -> None` in `pipeline.py`: reads a shallow copy of `adapter.last_usage`; accepts int/float (not bool) finite values only; sets `attempt.token_usage` to `{"input_tokens": ..., "output_tokens": ..., "cached_input_tokens": ...}` only if at least one token key was provided (and provides defaults of `0` for missing token keys in that dict only when any token key exists), plus `attempt.cost_usd` and `attempt.latency_ms` independently when numeric.
  - `PolicyPromptAdapter.run()` resets `self.last_usage = None`, runs the interceptor inside `dspy.utils.usage_tracker.track_usage()`, and on success sets `self.last_usage` with `input_tokens`/`output_tokens`/`cached_input_tokens` via `examples.gepa.run_live._dspy_usage_summary`, `cost_usd` via `_dspy_usage_cost`, and `latency_ms` from `time.perf_counter()`.

- [ ] **Step 1: Write failing tests.**

In `tests/unit/test_gepa_adapter_predict.py`:
```python
def test_adapter_predict_stamps_valid_last_usage():
    adapter = FakeAdapter()
    adapter.last_usage = {
        "input_tokens": 120,
        "output_tokens": 15,
        "cached_input_tokens": 40,
        "cost_usd": 0.0012,
        "latency_ms": 42.0,
        "ignored": "x",
    }
    collector = TraceCollector()
    config = collector.make_config(
        ConntrailConfig(sample_rate=1.0, async_mode=False, entropy_alert_threshold=0.0, capture_cost=False)
    )
    student = make_adapter_student(adapter, collector, config, "baseline")
    student(case="hello")
    attempt = collector.all_attempts[0]
    assert attempt.token_usage == {"input_tokens": 120, "output_tokens": 15, "cached_input_tokens": 40}
    assert attempt.cost_usd == 0.0012
    assert attempt.latency_ms == 42.0


def test_adapter_predict_ignores_malformed_last_usage():
    adapter = FakeAdapter()
    adapter.last_usage = {"input_tokens": True, "output_tokens": "bad", "cost_usd": float("nan")}
    collector = TraceCollector()
    config = collector.make_config(ConntrailConfig(sample_rate=1.0, async_mode=False))
    student = make_adapter_student(adapter, collector, config, "baseline")
    student(case="hello")
    attempt = collector.all_attempts[0]
    assert attempt.token_usage is None
    assert attempt.cost_usd is None
    assert attempt.latency_ms is None
```
In `tests/unit/test_gepa_pipeline.py`:
```python
def test_pipeline_cost_weight_uses_adapter_last_usage(fake_dspy):
    # Adapter sets baseline usage 100+10 tokens, improved usage 200+20 tokens.
    # With cost_weight=0.2, improved raw score 0.9 -> adjusted score 0.9 - 0.2*(220/110-1) = 0.7.
    # Assert feedback returned by GEPA metric reflects tokens and adjusted score; assert
    # suggestion.metrics["seed"]["total_input_tokens"] == ... and candidate metrics populated.
```
Write this test using the existing `FakeAdapter`/`_rollout` helpers, setting `adapter.last_usage` per instruction in `run`, and capture scores by wrapping/metric spy in the fake GEPA behavior.

In `tests/unit/examples/test_suggest_policy.py`:
```python
def test_policy_adapter_records_last_usage(monkeypatch):
    # monkeypatch suggest_policy.PolicyRouter to a tiny object returning resolution="refund"
    # monkeypatch dspy.context to contextlib.nullcontext
    # monkeypatch suggest_policy.track_usage to a contextmanager yielding a fake tracker
    # whose get_total_tokens() == {"openai/test": {"prompt_tokens": 10, "completion_tokens": 2,
    #   "prompt_tokens_details": {"cached_tokens": 1}}}
    # assert adapter.run("prompt", {"case": "x"}, ConntrailConfig(sample_rate=0.0, capture_cost=False))
    #   == {"resolution": "refund"}
    # assert adapter.last_usage == {"input_tokens": 10, "output_tokens": 2,
    #   "cached_input_tokens": 1, "cost_usd": None, "latency_ms": pytest.approx(...)}  (use any float check)
```
Also assert `PolicyPromptAdapter(lm=None).last_usage is None`.

- [ ] **Step 2: Run tests and verify failure.**
Run: `PYTHONPATH=src /tmp/opencode/venv/bin/python -m pytest tests/unit/test_gepa_adapter_predict.py tests/unit/test_gepa_pipeline.py -q`
Expected: FAIL because `PromptAdapter`/pipeline do not record `last_usage` (`TypeError` / `AttributeError` / missing metrics).

- [ ] **Step 3: Implement the contract.**
- In `suggestions.py`, add `last_usage: dict[str, Any] | None = None` on `PromptAdapter` and expand its docstring to document the shape and reset-on-run convention.
- In `pipeline.py`, add `_record_adapter_usage` and call it in `AdapterPredict.forward` immediately after `attempt = collector.end_attempt()` and before building the `dspy.Prediction`. Numbers must reject `bool`, require `math.isfinite`, and be copied (new dict).
- In `examples/gepa/suggest_policy.py`, wrap adapter `run` with `track_usage()` and set `last_usage`; keep `last_usage = None` if the call raises. Use `examples.gepa.run_live._dspy_usage_summary` and `_dspy_usage_cost` (local import or top-level) and `time.perf_counter()`.
- Do not change `PromptAttemptRecord` field types or existing feedback cost logic.

- [ ] **Step 4: Run tests and verify pass.**
Run: `PYTHONPATH=src /tmp/opencode/venv/bin/python -m pytest tests/unit/test_gepa_adapter_predict.py tests/unit/test_gepa_pipeline.py tests/unit/test_gepa_feedback.py -q`
Run (with dspy installed in trial env): `OPENAI_CS_DEMO_BACKEND=/tmp/opencode/trials/openai-cs-agents-demo/python-backend PYTHONPATH=src:. /tmp/opencode/openai-trial-venv/bin/python -m pytest tests/unit/examples/test_suggest_policy.py -q`
Expected: PASS.

- [ ] **Step 5: Commit.**
```bash
git add src/conntrail/gepa/suggestions.py src/conntrail/gepa/pipeline.py examples/gepa/suggest_policy.py tests/unit/test_gepa_adapter_predict.py tests/unit/test_gepa_pipeline.py tests/unit/examples/test_suggest_policy.py
git commit -m "gepa: let adapters report rollout usage for cost scoring"
```

---

### Task 2: Suggestion schema v1 and deterministic run manifest

**Files:**
- Modify: `src/conntrail/gepa/suggestions.py`
- Modify: `src/conntrail/gepa/pipeline.py`
- Modify: `src/conntrail/gepa/__init__.py`
- Test: `tests/unit/test_gepa_suggestions.py`, `tests/unit/test_gepa_pipeline.py`

**Interfaces:**
- Consumes: Task 1's adapter telemetry; existing `PromptSuggestion`, `PromptTarget`, `PromptConstraints`, `PromptSuggestionPipeline`.
- Produces:
  - `SUGGESTION_SCHEMA_VERSION = "1"` and export in `conntrail.gepa.__all__`.
  - `build_run_manifest(*, target_name: str, input_keys: tuple[str, ...], output_field: str, trainset: list[dict[str, Any]], valset: list[dict[str, Any]], holdout: list[dict[str, Any]], constraints: PromptConstraints, alpha: float, min_holdout: int, cost_weight: float, gepa_kwargs: dict[str, Any] | None) -> dict[str, Any]` exported from `conntrail.gepa`. Returns exactly keys: `schema_version`, `conntrail_version`, `target_name`, `input_keys`, `output_field`, `split_sizes`, `split_sha256`, `constraints`, `gate`, `cost_weight`, `budget`, `reflection_model`.
  - `PromptSuggestion` gains trailing fields `schema_version: str = SUGGESTION_SCHEMA_VERSION`, `manifest: dict[str, Any] = field(default_factory=dict)`. `__post_init__` raises `ValueError` for empty/whitespace `schema_version` and non-dict `manifest`; `from_dict` works with legacy dicts lacking both fields.
  - `PromptSuggestionPipeline.run()` sets `schema_version` and `manifest` via `build_run_manifest` using normalized `gepa_kwargs` (after `num_threads` default) and the effective target/constraints/alpha/min_holdout/cost_weight.

- [ ] **Step 1: Write failing tests.**

In `tests/unit/test_gepa_suggestions.py`:
```python
def test_run_manifest_has_expected_fields_and_stable_digests():
    from conntrail.gepa import SUGGESTION_SCHEMA_VERSION, build_run_manifest
    from conntrail.gepa import PromptConstraints
    train = [{"case": "b", "resolution": "refund"}, {"case": "a", "resolution": "refund"}]
    val = [{"case": "v", "resolution": "refund"}]
    hold = [{"case": f"h{i}", "resolution": "refund"} for i in range(5)]
    kwargs = dict(
        target_name="policy.instructions", input_keys=("case",), output_field="resolution",
        trainset=train, valset=val, holdout=hold,
        constraints=PromptConstraints(max_chars=200, protected=("must stay",)),
        alpha=0.05, min_holdout=5, cost_weight=0.1,
        gepa_kwargs={"max_metric_calls": 24, "reflection_lm": SimpleNamespace(model="openrouter/test"),
                     "num_threads": 1, "secret": "do-not-store"},
    )
    first = build_run_manifest(**kwargs)
    reordered_keys = [{ "resolution": "refund", "case": "b" }, { "resolution": "refund", "case": "a" }]
    second = build_run_manifest(**{**kwargs, "trainset": reordered_keys})
    reversed_split = build_run_manifest(**{**kwargs, "trainset": list(reversed(train))})
    assert first["schema_version"] == SUGGESTION_SCHEMA_VERSION == "1"
    assert first["split_sizes"] == {"trainset": 2, "valset": 1, "holdout": 5}
    assert len(first["split_sha256"]["trainset"]) == 64
    assert first["split_sha256"]["trainset"] == second["split_sha256"]["trainset"]  # key-order stable
    assert first["split_sha256"]["trainset"] != reversed_split["split_sha256"]["trainset"]  # order matters
    assert first["constraints"] == {"max_chars": 200, "max_growth": None, "protected": ["must stay"], "allow_empty": False}
    assert first["gate"] == {"alpha": 0.05, "min_holdout": 5}
    assert first["budget"] == {"max_metric_calls": 24, "num_threads": 1}
    assert first["reflection_model"] == "openrouter/test"
    assert "secret" not in first and "do-not-store" not in str(first)


def test_prompt_suggestion_defaults_legacy_payload_and_validates_manifest():
    legacy = {... existing kwargs without schema_version/manifest ...}
    s = PromptSuggestion.from_dict(legacy)
    assert s.schema_version == "1" and s.manifest == {}
    with pytest.raises(ValueError):
        PromptSuggestion(**{**legacy, "schema_version": "  "})
    with pytest.raises(ValueError):
        PromptSuggestion(**{**legacy, "manifest": "not-a-dict"})  # type: ignore[arg-type]


def test_existing_trial_artifacts_load_with_defaults():
    # Load docs/trials/2026-12-23-agent-squad/suggestion.json with PromptSuggestion.from_dict
    # and assert schema_version == "1" and manifest == {}.
```
In `tests/unit/test_gepa_pipeline.py`:
```python
def test_pipeline_populates_schema_version_and_manifest(fake_dspy):
    # existing recommended pipeline test; assert suggestion.schema_version == "1",
    # manifest["target_name"] == "policy.instructions",
    # manifest["split_sizes"] == {"trainset": 2, "valset": 1, "holdout": 5},
    # manifest["gate"] == {"alpha": 0.05, "min_holdout": 5},
    # manifest["budget"]["max_metric_calls"] present when passed, and
    # manifest["reflection_model"] from reflection_lm fake if provided.
```
- [ ] **Step 2: Run tests and verify failure.**
Run: `PYTHONPATH=src /tmp/opencode/venv/bin/python -m pytest tests/unit/test_gepa_suggestions.py tests/unit/test_gepa_pipeline.py -q`
Expected: FAIL (`ImportError` / unexpected keyword and missing fields).

- [ ] **Step 3: Implement schema v1 + manifest.**
- Add `SUGGESTION_SCHEMA_VERSION`, `_split_digest`, `build_run_manifest` in `suggestions.py`; use canonical JSON with sorted keys/separators `(",", ":")` and SHA-256. Import version lazily inside function: `from conntrail import __version__`.
- Add fields/defaults/validation on `PromptSuggestion`; ensure `from_dict` tolerates legacy missing fields but passes through unknown keys? Keep `cls(**data)` and let defaults apply; reject unknown keys naturally via TypeError (acceptable).
- Update `pipeline.py` to call `build_run_manifest` after compiling `gepa_kwargs` and before constructing `PromptSuggestion`.
- Export `SUGGESTION_SCHEMA_VERSION` and `build_run_manifest` from `conntrail/gepa/__init__.py`.
- Ensure JSON serialization of manifest survives `json.dumps`.

- [ ] **Step 4: Run tests and verify pass.**
Run: `PYTHONPATH=src /tmp/opencode/venv/bin/python -m pytest tests/unit/test_gepa_suggestions.py tests/unit/test_gepa_pipeline.py -q`
Expected: PASS.

- [ ] **Step 5: Commit.**
```bash
git add src/conntrail/gepa/suggestions.py src/conntrail/gepa/pipeline.py src/conntrail/gepa/__init__.py tests/unit/test_gepa_suggestions.py tests/unit/test_gepa_pipeline.py
git commit -m "gepa: version suggestion artifacts and add run manifest"
```

---

### Task 3: Persist and render provenance through collector, CLI, and dashboard

**Files:**
- Create: `src/conntrail_server/migrations/0006_suggestion_provenance.sql`
- Modify: `src/conntrail_server/store.py`
- Modify: `src/conntrail_server/routes/gepa.py`
- Modify: `src/conntrail_dashboard/templates/before_after.html`
- Test: `tests/unit/server/test_gepa_route.py`, `tests/unit/dashboard/test_before_after.py`, `tests/unit/test_cli.py`

**Interfaces:**
- Consumes: Task 2's `PromptSuggestion.to_dict()` shape with `schema_version` / `manifest`.
- Produces:
  - Migration `0006_suggestion_provenance.sql`:
    `ALTER TABLE gepa_suggestions ADD COLUMN schema_version TEXT NOT NULL DEFAULT '1';`
    `ALTER TABLE gepa_suggestions ADD COLUMN manifest TEXT NOT NULL DEFAULT '{}';`
  - `store._GEPA_SUGGESTION_COLUMNS` includes `schema_version`, `manifest`; `_GEPA_SUGGESTION_JSON_COLUMNS` includes `"manifest"`.
  - `GepaSuggestionIn` and `GepaSuggestionOut` include `schema_version: str = "1"` and `manifest: dict[str, Any] = Field(default_factory=dict)`; request/response round-trip them.
  - `before_after.html` shows `schema v{{ s.schema_version or "1" }}` in suggestion meta and, when `s.manifest` is non-empty, a `<dt>Run manifest</dt>` line with split sizes, short digests, reflection model, and budget.

- [ ] **Step 1: Write failing tests.**

In `tests/unit/server/test_gepa_route.py`:
```python
def test_suggestion_provenance_round_trips(client):
    payload = _suggestion_payload()
    payload["schema_version"] = "1"
    payload["manifest"] = {"split_sizes": {"trainset": 18, "valset": 6, "holdout": 24},
                           "reflection_model": "openrouter/deepseek/deepseek-v4.1-flash"}
    assert client.post("/v1/gepa-suggestions", json=payload).status_code == 201
    got = client.get("/v1/gepa-suggestions", params={"run_id": "run-1"}).json()["suggestions"][0]
    assert got["schema_version"] == "1"
    assert got["manifest"] == payload["manifest"]


def test_legacy_suggestion_payload_defaults_provenance(client):
    payload = _suggestion_payload()
    assert "schema_version" not in payload and "manifest" not in payload
    assert client.post("/v1/gepa-suggestions", json=payload).status_code == 201
    got = client.get("/v1/gepa-suggestions", params={"run_id": "run-1"}).json()["suggestions"][0]
    assert got["schema_version"] == "1" and got["manifest"] == {}
```
In `tests/unit/dashboard/test_before_after.py`: update `_suggestion()` fixture to include `schema_version: "1"` and `manifest` with split sizes/digest/model/budget; add assertions in `test_renders_recommended_suggestion_panel` for `"schema v1"`, `"Run manifest"`, `"18"`, `"deepseek"`; keep legacy test with suggestion dict lacking fields renders `"schema v1"` without crashing.

In `tests/unit/test_cli.py`: `_fake_suggestion` include schema_version/manifest; assert posted suggestion payload includes `schema_version == "1"` and manifest dict.

- [ ] **Step 2: Run tests and verify failure.**
Run: `PYTHONPATH=src /tmp/opencode/venv/bin/python -m pytest tests/unit/server/test_gepa_route.py tests/unit/dashboard/test_before_after.py tests/unit/test_cli.py -q`
Expected: FAIL (422/extra fields dropped, missing template strings, missing payload fields).

- [ ] **Step 3: Implement persistence and rendering.**
- Add migration `0006` (never edit 0005).
- Update store constants; ensure `insert_gepa_suggestion` JSON-serializes `manifest` and writes `schema_version`; `row_to_dict` parses it.
- Update `GepaSuggestionIn`/`Out`; add `Field` import from pydantic; use defaults for old payloads.
- Update template; escape values naturally via Jinja (`{{ ... }}`). Format digests `[:12]`; budget JSON snippet or `k=v` join; guard missing manifest keys with `.get`.
- No changes to core trace routes.

- [ ] **Step 4: Run tests and verify pass.**
Run: `PYTHONPATH=src /tmp/opencode/venv/bin/python -m pytest tests/unit/server/test_gepa_route.py tests/unit/dashboard/test_before_after.py tests/unit/test_cli.py -q`
Expected: PASS.

- [ ] **Step 5: Commit.**
```bash
git add src/conntrail_server/migrations/0006_suggestion_provenance.sql src/conntrail_server/store.py src/conntrail_server/routes/gepa.py src/conntrail_dashboard/templates/before_after.html tests/unit/server/test_gepa_route.py tests/unit/dashboard/test_before_after.py tests/unit/test_cli.py
git commit -m "gepa: persist suggestion schema version and manifest"
```

---

### Task 4: Real-DSPy, public API, and end-to-end contract tests + pipeline hardening

**Files:**
- Modify: `src/conntrail/gepa/pipeline.py`
- Modify: `tests/integration/test_gepa_suggestions_live.py`
- Create: `tests/unit/test_gepa_public_api.py`
- Create: `tests/unit/test_gepa_contract_real_dspy.py`
- Create: `tests/unit/test_gepa_e2e.py`
- Test: `tests/unit/test_gepa_pipeline.py`

**Interfaces:**
- Consumes: Tasks 1–3's `last_usage`, `schema_version`, `manifest`, server route and dashboard.
- Produces:
  - `PromptSuggestionPipeline.run()` validates the compiled student: after `optimized = optimizer.compile()`, require `instructions = getattr(getattr(optimized, "predictor", None), "signature", None)` to exist and `.instructions` to be a non-empty `str`; otherwise raise `RuntimeError("GEPA returned an optimized program without predictor instructions")`. Do not call `on_suggestion` on failure.
  - `tests/unit/test_gepa_public_api.py` asserts every required public export name from the spec is in `conntrail.gepa.__all__` and resolves to an object, and that `import conntrail; import conntrail.cli; import conntrail.gepa` succeeds in a subprocess with `sys.modules["dspy"] = None`.
  - `tests/unit/test_gepa_contract_real_dspy.py` (with `pytest.importorskip("dspy")`) runs a scripted real-DSPy suggestion: adapter baseline wrong for all 5 holdout cases, improved prompt correct for all 5; scripted proposer returns `"improved prompt"`; assert `status == "recommended"`, holdout `delta == 1.0`, `p_value == pytest.approx(1/32)`, `constraints["violations"] == []`, manifest `split_sizes`/`split_sha256` populated, `schema_version == "1"`, and baseline target string unchanged.
  - `tests/unit/test_gepa_e2e.py` posts `suggestion.to_dict()` to real `create_app` collector `TestClient`, fetches `/v1/gepa-suggestions`, and asserts dashboard `/before-after?run_id=...` renders status, diff, `schema v1`, and manifest split sizes.

- [ ] **Step 1: Write failing tests.**
- Add `test_pipeline_rejects_optimized_program_without_instructions` to `tests/unit/test_gepa_pipeline.py`: fake GEPA behavior returns `SimpleNamespace()`; `with pytest.raises(RuntimeError, match="without predictor instructions"): pipeline.run()`; assert `on_suggestion` not called.
- Write the three new test files as specified (use existing `_TracedProbeAdapter`/`Proposer` pattern from `test_gepa_adapter_predict.py`; the real-DSPy test must not require API keys).
- Strengthen `tests/integration/test_gepa_suggestions_live.py::test_suggestion_runs_with_real_dspy`:
  - Read `examples/gepa/policy_prompt.txt` bytes before and after; assert unchanged.
  - Assert `suggestion.schema_version == "1"`, `set(suggestion.manifest) >= {"split_sizes", "split_sha256", "gate", "reflection_model"}`.
  - Assert `if suggestion.status == "recommended": suggestion.gate["passed"] is True and suggestion.holdout["passed"] is True and not suggestion.constraints["violations"]`, else `suggestion.gate["passed"] is False`.

- [ ] **Step 2: Run tests and verify failure.**
Run: `PYTHONPATH=src /tmp/opencode/venv/bin/python -m pytest tests/unit/test_gepa_public_api.py tests/unit/test_gepa_pipeline.py -q`
Expected: new pipeline runtime test fails with `AttributeError` instead of `RuntimeError`; public API test may fail if exports incomplete.
Run: `PYTHONPATH=src:. /tmp/opencode/openai-trial-venv/bin/python -m pytest tests/unit/test_gepa_contract_real_dspy.py tests/unit/test_gepa_e2e.py -q`
Expected: FAIL until hardening/wiring lands.

- [ ] **Step 3: Implement hardening + tests.**
- In `pipeline.py` after `optimized = optimizer.compile()`, validate predictor signature/instructions with the exact error message. Keep existing behavior otherwise.
- Add/complete test files; no source changes beyond `pipeline.py` expected if Tasks 1–3 are complete.

- [ ] **Step 4: Run tests and verify pass.**
Run: `PYTHONPATH=src /tmp/opencode/venv/bin/python -m pytest tests/unit/test_gepa_public_api.py tests/unit/test_gepa_pipeline.py tests/unit/test_gepa_e2e.py -q`
Run: `PYTHONPATH=src:. /tmp/opencode/openai-trial-venv/bin/python -m pytest tests/unit/test_gepa_contract_real_dspy.py -q`
Expected: PASS (real-DSPy test runs in trial env; in base env without dspy it skips).

- [ ] **Step 5: Commit.**
```bash
git add src/conntrail/gepa/pipeline.py tests/integration/test_gepa_suggestions_live.py tests/unit/test_gepa_public_api.py tests/unit/test_gepa_contract_real_dspy.py tests/unit/test_gepa_e2e.py tests/unit/test_gepa_pipeline.py
git commit -m "gepa: harden optimizer contract and add end-to-end tests"
```

---

### Task 5: Provider transport contract and smoke test

**Files:**
- Modify: `tests/unit/examples/test_gepa_make_lm.py`
- Create: `tests/integration/test_gepa_provider_smoke.py`
- Modify: `examples/gepa/run_live.py` (docstring only if needed for supported providers)

**Interfaces:**
- Consumes: `examples.gepa.run_live.make_lm`.
- Produces:
  - Unit tests for missing keys: `test_openrouter_missing_key_raises_runtime_error` and `test_anthropic_missing_key_raises_runtime_error` assert `RuntimeError` naming `OPENROUTER_API_KEY` / `ANTHROPIC_API_KEY`.
  - `test_make_lm_never_imports_litellm`: monkeypatch `builtins.__import__` to raise `AssertionError` for names starting with `"litellm"`, then build OpenRouter, Anthropic, and local LMs; assert all `engine == "lm15"`.
  - `tests/integration/test_gepa_provider_smoke.py`:
```python
@pytest.mark.integration
def test_configured_provider_smoke():
    model = os.environ.get("CONNTRAIL_GEPA_SMOKE_MODEL")
    if not model:
        pytest.skip("set CONNTRAIL_GEPA_SMOKE_MODEL to run provider smoke")
    from examples.gepa.run_live import make_lm
    lm = make_lm(model, max_tokens=32)
    result = lm("Reply with only: OK")
    assert isinstance(result, list) and result and str(result[0]).strip()
```
(Verify actual dspy `LM.__call__` return shape in trial env before finalizing; if it returns list[str] or str adapt assertion to non-empty.)

- [ ] **Step 1: Write failing tests** as above; run `PYTHONPATH=src /tmp/opencode/venv/bin/python -m pytest tests/unit/examples/test_gepa_make_lm.py -q` (skips if no dspy; in trial env run the make_lm tests with `/tmp/opencode/openai-trial-venv/bin/python -m pytest tests/unit/examples/test_gepa_make_lm.py -q`).
- [ ] **Step 2: Run tests and verify failure** (missing-key tests may already pass; `test_make_lm_never_imports_litellm` exposes any accidental import path).
- [ ] **Step 3: Implement any missing error handling/docstrings** in `make_lm` (do not change `engine="lm15"` or add LiteLLM); add smoke test.
- [ ] **Step 4: Run tests and verify pass**
Run: `PYTHONPATH=src /tmp/opencode/openai-trial-venv/bin/python -m pytest tests/unit/examples/test_gepa_make_lm.py -q`
Run: `PYTHONPATH=src /tmp/opencode/venv/bin/python -m pytest tests/integration/test_gepa_provider_smoke.py -q`
Expected: PASS (unit tests pass; smoke test skips without env).
- [ ] **Step 5: Commit.**
```bash
git add tests/unit/examples/test_gepa_make_lm.py tests/integration/test_gepa_provider_smoke.py examples/gepa/run_live.py
git commit -m "gepa: pin provider transport contract and add smoke test"
```

---

### Task 6: Support guide and docs updates

**Files:**
- Create: `docs/GEPA.md`
- Modify: `README.md`
- Modify: `AGENTS.md`
- Modify: `docs/TESTING.md`

**Interfaces:**
- Consumes: Tasks 1–5 behavior/contracts.
- Produces: user-facing support guide with exact sections: Support status; Install; Public API; Providers; Adapter contract (`last_usage` shape); Cost scoring; Holdout gate/statuses; Schema v1 + manifest; Review workflow/no auto-apply; Limitations; Runnable example; Troubleshooting.
- Root README updates:
  - In `### Prompt-improvement suggestions (extension of the same path)` start with exact line:
    `**Support status:** supported opt-in path, human-reviewed. Suggestions are artifacts and never auto-applied.`
  - Link to `docs/GEPA.md`.
  - Replace "extension of the same path" heading? Keep existing anchors but add support status; no "experimental" wording.
- `AGENTS.md`: update the GEPA suggestions bullet to mention `PromptAdapter.last_usage`, schema v1 + manifest, supported opt-in status; keep existing gate/no-auto-apply facts.
- `docs/TESTING.md`: add rows/commands for `test_gepa_public_api.py`, `test_gepa_contract_real_dspy.py`, `test_gepa_e2e.py`, provider smoke env var; update verified results count after Task 8 (placeholder count replaced in Task 8).

- [ ] **Step 1: Write docs** per section outline; include a minimal adapter snippet with `last_usage` and a `conntrail suggest` command; document that OpenRouter/Anthropic/local use native `lm15` and LiteLLM is optional.
- [ ] **Step 2: Verify docs**
Run: `grep -n "support status\|last_usage\|schema_version\|manifest\|lm15" docs/GEPA.md README.md AGENTS.md`
Run: `grep -rn "experimental" README.md AGENTS.md docs/GEPA.md docs/TESTING.md`; Expected: no matches for GEPA/CPE-GEPA experimental wording.
- [ ] **Step 3: Commit.**
```bash
git add docs/GEPA.md README.md AGENTS.md docs/TESTING.md
git commit -m "docs: add GEPA support guide and status"
```

---

### Task 7: Website label flip + static copy guard test

**Files:**
- Create: `tests/unit/test_site_copy.py`
- Modify: `demo/site/index.html`, `use-cases.html`, `live.html`, `how-it-works.html`, `compare.html`, `pricing.html`, `contact.html`, `trials.html`, `demo/site/README.md`

**Interfaces:**
- Consumes: exact support label copy from spec.
- Produces:
  - All full footers use `<strong>Opt-in:</strong> traces feeding prompt optimization.` + `<a href="trials.html">External trials</a>`; `live.html` compact footer uses `Opt-in: traces feeding prompt optimization →` + `<a href="trials.html">external trials</a>`.
  - `trials.html` lead contract starts `Opt-in: traces feeding prompt optimization.` and retains reviewable-artifact/no-auto-apply statement.
  - `compare.html` cell `<span class="c-yes">Yes</span> (opt-in, human-reviewed CPE-GEPA suggestions)`.
  - `demo/site/README.md` constraint text uses `opt-in and human-reviewed` and no `**experimental**`.
  - `tests/unit/test_site_copy.py` asserts no `Experimental:` or `>Experimental<` in `demo/site/*.html`, `trials.html` has the opt-in contract, `compare.html` has the new cell, all pages have `trials.html`, and README constraint matches.

- [ ] **Step 1: Write failing test** in `tests/unit/test_site_copy.py` (pure file reads, no server); run `PYTHONPATH=src /tmp/opencode/venv/bin/python -m pytest tests/unit/test_site_copy.py -q`; expect failure on "Experimental".
- [ ] **Step 2: Apply exact label copy** across all listed files; keep existing layout/classes and links.
- [ ] **Step 3: Run test and grep**
Run: `PYTHONPATH=src /tmp/opencode/venv/bin/python -m pytest tests/unit/test_site_copy.py -q`
Run: `grep -rn "Experimental" demo/site`; Expected: no matches (except none).
- [ ] **Step 4: Verify HTML parse** with existing check command `python3 -c ...` or `python -m pytest tests/unit/test_demo_fixtures.py -q`; expect clean.
- [ ] **Step 5: Commit.**
```bash
git add tests/unit/test_site_copy.py demo/site
git commit -m "site: graduate GEPA copy from experimental to opt-in"
```

---

### Task 8: Release verification and graduation evidence

**Files:**
- Modify: `docs/TESTING.md` (§6 verified results + new command rows)
- Test: all unit suite, lint, deterministic real-DSPy contract test, optional provider smoke

**Interfaces:**
- Consumes: Tasks 1–7.
- Produces: recorded verification evidence that all graduation criteria are met; no feature code changes unless a verification failure exposes one.

- [ ] **Step 1: Run base unit suite + lint.**
Run: `PYTHONPATH=src /tmp/opencode/venv/bin/python -m pytest tests/unit -m "not integration" -q && /tmp/opencode/venv/bin/ruff check .`
Expected: all pass, ruff clean; capture exact passed count.

- [ ] **Step 2: Run real-DSPy contract test in the trial venv.**
Run: `PYTHONPATH=src:. /tmp/opencode/openai-trial-venv/bin/python -m pytest tests/unit/test_gepa_contract_real_dspy.py tests/unit/examples/test_gepa_make_lm.py -q`
Expected: pass (no API key needed).

- [ ] **Step 3: Run live integration checks when keys/rig are available.**
Run: `PYTHONPATH=src:. /tmp/opencode/openai-trial-venv/bin/python -m pytest tests/integration/test_gepa_suggestions_live.py -m "integration or slow" -q`
Run (optional provider smoke): `CONNTRAIL_GEPA_SMOKE_MODEL=openrouter/deepseek/deepseek-v4.1-flash PYTHONPATH=src:. /tmp/opencode/openai-trial-venv/bin/python -m pytest tests/integration/test_gepa_provider_smoke.py -m integration -q`
Expected: pass when `.env` key available; record exact status in `docs/TESTING.md`; note skipped tests if keys absent.

- [ ] **Step 4: Verify graduation checklist.**
- `grep -rn "Experimental" demo/site README.md docs/GEPA.md docs/TESTING.md` returns nothing for GEPA labels.
- `git diff` shows no target prompt files mutated by runs (`examples/gepa/policy_prompt.txt` unchanged).
- `docs/GEPA.md` has support status and provider matrix; README has support status line and link.
- Old trial artifacts still load with `PromptSuggestion.from_dict` (tested in Task 2).

- [ ] **Step 5: Update `docs/TESTING.md` §6 with actual command outputs and commit.**
```bash
git add docs/TESTING.md
git commit -m "docs: record GEPA graduation verification results"
```
