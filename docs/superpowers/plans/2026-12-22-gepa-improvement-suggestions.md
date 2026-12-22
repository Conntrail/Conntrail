# GEPA Prompt Improvement Suggestions Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend Conntrail's CPE-GEPA path with a fail-closed suggestion pipeline that uses GEPA to propose improved prompt instructions, verifies them on a frozen holdout set, and delivers a reviewable diff with evidence through the collector, dashboard, and CLI.

**Architecture:** `conntrail.gepa` gains prompt targets, constraints, a codebase adapter protocol, a real `dspy.Predict` subclass that runs the adapter and records dspy traces for GEPA reflection, and a suggestion pipeline reusing `CPEGEPAOptimizer`/`dspy.GEPA`. Suggestions are persisted in a new `gepa_suggestions` SQLite table and exposed through collector routes, the shared client, the dashboard before/after page, and a `conntrail suggest` harness CLI. Nothing auto-applies or mutates user source; existing measurement, optimizer, attempts, and dashboard behavior remain intact.

**Tech Stack:** Python 3.11+, DSPy 3.x (optional `gepa` extra) + GEPA, FastAPI/Pydantic, sqlite migrations, Jinja2 dashboard templates, pytest.

**Spec:** `docs/superpowers/specs/2026-12-22-gepa-improvement-suggestions-design.md`

## Global Constraints

- Extend the existing `CPEGEPAOptimizer` / `dspy.GEPA` path; do not replace it or implement a native GEPA search. `dspy` stays an optional extra and must only import lazily (importing `conntrail`/CLI without `gepa` must keep working).
- No automatic application: never write target files, mutate user agents, commit, open PRs, or deploy from the suggestion pipeline/CLI. Suggestions are read-only output.
- One target instruction text per run; no code evolution, source discovery, synthetic dataset generation, session mining, or multi-component joint optimization.
- Holdout examples are never passed to `CPEGEPAOptimizer`; duplicates across trainset/valset/holdout raise before model calls; gate fails closed (`recommended` only when constraints pass, `delta > 0`, `p < alpha`, and `n >= min_holdout`; defaults `alpha=0.05`, `min_holdout=5`).
- Status values are exactly `"recommended"`, `"rejected"`, `"no_change"`. Diff is a unified diff with `current/<target_name>` and `suggested/<target_name>` headers and no timestamps. Rationale is deterministic evidence from holdout + attempts, not invented reflection transcripts.
- Suggestion evidence metrics/rationale always refer to the exact GEPA-selected optimized prompt that becomes `suggested_prompt` (not the dashboard's independently selected best candidate). Missing attempts for that prompt stay `null`.
- Pipeline `ConntrailConfig` defaults/forces synchronous trace collection: `async_mode=False`, `entropy_alert_threshold=0.0`, `sample_rate=1.0` (preserve other base config fields). Holdout evaluation uses a no-trace config (`sample_rate=0.0`, `capture_cost=False`, `async_mode=True`, `on_alert=None`, `exporter=None`).
- New collector migration is `suggestions` -> `0005_gepa_suggestions.sql`; never edit applied migrations. New routes live in `src/conntrail_server/routes/gepa.py` behind the existing `require_api_key` router dependency.
- CLI exit codes: `0` recommended, `1` rejected/no_change (valid run, no deployable suggestion), `2` invalid input/harness/pipeline error. When `--collector-url` is set, POST attempts and suggestion under the same `run_id`; persistence failures warn and still write local JSON/diff.
- Do not change `demo/site/` or marketing copy. Existing `/v1/gepa-attempts`, before/after dashboard behavior, and `CPEGEPAOptimizer` public call signatures must remain backward compatible.

## Review Focus

- An adapter that emits no Conntrail traces (task-score-only mode) must still complete a suggestion run and state in the rationale that no CPE traces were available; it must not crash in feedback or rationale building.
- Gold labels must not leak into the adapter: `adapter.run` receives only the declared `input_keys`, never `output_field` or other example columns.
- An adapter exception during a GEPA rollout must abort the open trace attempt without corrupting the next attempt; an exception during holdout scoring counts as score `0.0` and is reported as an error count.
- Degenerate holdouts (ties, zero delta, fewer than `min_holdout`, n=5 with a clean sweep) must produce the mathematically correct gate decision and p-value without division-by-zero.
- A malformed harness, invalid task, or unreachable collector in `conntrail suggest` must produce exit code `2` for invalid input, or a warning plus local JSON/diff + exit `1`/`0` for collector failure; it must not lose local output.

---

### Task 1: Suggestion primitives, constraints, statistics, and artifact schema

**Files:**
- Create: `src/conntrail/gepa/suggestions.py`
- Modify: `src/conntrail/gepa/__init__.py`
- Test: `tests/unit/test_gepa_suggestions.py` (new)

**Interfaces:**
- Consumes: none from earlier tasks.
- Produces:
  - `@dataclass(frozen=True) class PromptConstraints: max_chars: int | None = None; max_growth: float | None = None; protected: tuple[str, ...] = (); allow_empty: bool = False` (validates `max_chars >= 0`, `max_growth >= 0`).
  - `@dataclass(frozen=True) class PromptTarget: name: str; instructions: str; constraints: PromptConstraints = field(default_factory=PromptConstraints)` (rejects empty/whitespace `name`).
  - `class PromptAdapter(Protocol): input_keys: tuple[str, ...]; output_field: str; def run(self, instructions: str, inputs: dict[str, Any], config: ConntrailConfig) -> dict[str, Any]: ...; def metric(self, gold: dict[str, Any], output: dict[str, Any]) -> float: ...`
  - `constraint_violations(candidate: str, baseline: str, constraints: PromptConstraints) -> list[str]`
  - `validate_example_splits(trainset: list[dict[str, Any]], valset: list[dict[str, Any]], holdout: list[dict[str, Any]], *, input_keys: tuple[str, ...], output_field: str) -> None`
  - `paired_permutation_test(baseline_scores: Sequence[float], candidate_scores: Sequence[float], *, alpha: float = 0.05, seed: int = 0) -> dict[str, Any]` returning keys `n`, `baseline_mean`, `candidate_mean`, `delta`, `p_value`, `alpha`, `passed`.
  - `build_unified_diff(baseline: str, candidate: str, target_name: str) -> str`
  - `@dataclass class PromptSuggestion` with fields `suggestion_id: str; run_id: str; target_name: str; baseline_prompt: str; suggested_prompt: str; diff: str; status: Literal["recommended", "rejected", "no_change"]; rationale: str; metrics: dict[str, Any]; constraints: dict[str, Any]; holdout: dict[str, Any]; gate: dict[str, Any]; created_at: str`, plus `to_dict() -> dict[str, Any]` and `@classmethod from_dict(cls, data: dict[str, Any]) -> PromptSuggestion`.

- [ ] **Step 1: Write failing tests** in `tests/unit/test_gepa_suggestions.py`:
  - `test_constraints_allow_valid_candidate`: candidate differs, under limits, contains protected phrase -> no violations.
  - `test_constraints_reject_empty_and_whitespace`: candidate `""` or `"   "` when `allow_empty=False` returns a violation mentioning `"empty"`.
  - `test_constraints_reject_max_chars_and_growth`: baseline `"1234567890"`, candidate 11 chars; `max_chars=10` -> violation mentioning `"max_chars"`; `max_growth=0.1` -> candidate > 11 chars violates, 10-or-11 chars within growth passes. (`max_growth=0.0` means candidate must not exceed baseline length.)
  - `test_constraints_reject_missing_protected_phrase`: protected `("must escalate",)` absent -> violation naming the phrase.
  - `test_constraints_reject_identical_candidate`? Identical is allowed by `constraint_violations` (no-change is handled by the pipeline), so assert it returns `[]`.
  - `test_target_and_constraints_validation`: empty target name raises `ValueError`; negative `max_chars`/`max_growth` raises `ValueError`.
  - `test_validate_example_splits_accepts_disjoint_sets`; `test_validate_example_splits_rejects_missing_input_or_output`: missing input key or output field raises `ValueError`; `test_validate_example_splits_rejects_overlap`: same `case` value in train and holdout (or val/holdout) raises `ValueError` naming the overlap; `test_validate_example_splits_rejects_empty_split`.
  - `test_paired_permutation_exact_clean_sweep`: `baseline=[0,0,0,0,0]`, `candidate=[1,1,1,1,1]` -> `n == 5`, `delta == 1.0`, `p_value == pytest.approx(1/32)`, `passed is True`.
  - `test_paired_permutation_ties_are_not_significant`: identical lists -> `delta == 0.0`, `passed is False`; mixed positive/negative -> `passed is False`.
  - `test_paired_permutation_mismatched_lengths_raise` and empty inputs raise `ValueError`.
  - `test_paired_permutation_monte_carlo_is_deterministic`: n=20 all-positive returns `passed is True` and same `p_value` across two calls with `seed=0`; exact n<=14 path is not used for n=20.
  - `test_unified_diff_has_expected_headers_and_change`: baseline `"old line"`, candidate `"new line"` -> contains `--- current/<name>`, `+++ suggested/<name>`, `-old line`, `+new line`; identical -> `""`.
  - `test_prompt_suggestion_round_trips_dict`: all fields survive `to_dict`/`from_dict`.

- [ ] **Step 2: Run tests to verify failure**: `PYTHONPATH=src python -m pytest tests/unit/test_gepa_suggestions.py -q` (expect import/attribute errors).

- [ ] **Step 3: Implement `src/conntrail/gepa/suggestions.py` and export** the new public names from `src/conntrail/gepa/__init__.py`:
  - `constraint_violations` checks in a deterministic order: empty, `max_chars`, `max_growth` (candidate length > `len(baseline) * (1 + max_growth)`; handle empty baseline so growth cap allows only empty unless candidate empty; use integer-safe comparison via `len(candidate) > len(baseline) * (1 + max_growth)`), each protected literal, with violation strings containing the relevant key/phrase.
  - `validate_example_splits` requires non-empty lists, each example a mapping with all `input_keys` and `output_field`, and computes canonical keys with `json.dumps([example.get(k) for k in input_keys], sort_keys=True, default=str)`; reject duplicate canonical keys within or across splits with a message naming the overlapping split pair.
  - `paired_permutation_test`: raise `ValueError` if lengths mismatch or zero length; compute paired diffs `candidate_i - baseline_i`; for `n <= 14` enumerate all `2^n` sign assignments with `itertools.product((-1, 1), repeat=n)`, `p = count(mean_permuted >= delta - 1e-12) / 2**n`; for `n > 14` use `random.Random(seed)` with 10,000 permutations and `p = (count + 1) / 10001`; return plain Python floats/ints/bools; `passed = delta > 0 and p_value < alpha`.
  - `build_unified_diff` uses `difflib.unified_diff(baseline.splitlines(), candidate.splitlines(), fromfile=f"current/{target_name}", tofile=f"suggested/{target_name}", lineterm="")` joined by `"\n"`.
  - `PromptSuggestion.to_dict` returns all fields in a stable key order; `from_dict` reconstructs; validate `status` is one of the three literals in `__post_init__`.

- [ ] **Step 4: Run tests to verify pass**: `PYTHONPATH=src python -m pytest tests/unit/test_gepa_suggestions.py -q` (all pass).

- [ ] **Step 5: Commit**:
  ```bash
  git add src/conntrail/gepa/suggestions.py src/conntrail/gepa/__init__.py tests/unit/test_gepa_suggestions.py
  git commit -m "gepa: suggestion constraints, gate stats, and artifact schema"
  ```

---

### Task 2: Traced adapter predictor and suggestion pipeline

**Files:**
- Create: `src/conntrail/gepa/pipeline.py`
- Modify: `src/conntrail/gepa/schema.py`, `src/conntrail/gepa/feedback.py`, `src/conntrail/gepa/bridge.py`, `src/conntrail/gepa/__init__.py`
- Test: `tests/unit/test_gepa_pipeline.py` (new), `tests/unit/test_gepa_feedback.py`, `tests/unit/test_gepa_bridge.py`, `tests/unit/test_gepa_adapter_predict.py` (new)

**Interfaces:**
- Consumes: Task 1's `PromptTarget`, `PromptConstraints`, `PromptAdapter`, `constraint_violations`, `validate_example_splits`, `paired_permutation_test`, `build_unified_diff`, `PromptSuggestion`; existing `CPEGEPAOptimizer`, `TraceCollector`, `CPEFeedbackFunction`, `PromptAttemptRecord`.
- Produces:
  - `PromptAttemptRecord.feedback: str | None = None`; `CPEFeedbackFunction.__call__` sets `latest.feedback` to the final feedback string before `on_attempt_scored` fires.
  - `TraceCollector.abort_attempt() -> None` (clears `_current`, appends nothing; raises `RuntimeError` if no active attempt).
  - `@dataclass class SuggestionTask` in `pipeline.py`: `target: PromptTarget; adapter: PromptAdapter; trainset: list[dict[str, Any]]; valset: list[dict[str, Any]]; holdout: list[dict[str, Any]]; gepa_kwargs: dict[str, Any] | None = None; base_conntrail_config: ConntrailConfig | None = None; cost_weight: float = 0.1; alpha: float = 0.05; min_holdout: int = 5`.
  - `make_adapter_student(adapter: PromptAdapter, collector: TraceCollector, config: ConntrailConfig, instructions: str) -> Any` returning a `dspy.Module` with `.predictor` (an `AdapterPredict` subclass of `dspy.Predict` initialized via dynamic `dspy.Signature(f"{', '.join(input_keys)} -> {output_field}").with_instructions(instructions)`).
  - `class PromptSuggestionPipeline` with `__init__(self, *, target, adapter, trainset, valset, holdout, gepa_kwargs=None, base_conntrail_config=None, cost_weight=0.1, alpha=0.05, min_holdout=5, run_id=None, on_attempt_scored=None, on_suggestion=None) -> None` and `run(self) -> PromptSuggestion`; stores `self.optimizer: CPEGEPAOptimizer | None` after construction/run.
  - `suggest_prompt(**kwargs) -> PromptSuggestion` convenience wrapper constructing `PromptSuggestionPipeline(**kwargs).run()`.
  - Export `SuggestionTask`, `PromptSuggestionPipeline`, `make_adapter_student`, `suggest_prompt` from `conntrail.gepa`.

- [ ] **Step 1: Write failing tests**:
  - In `tests/unit/test_gepa_feedback.py`: `test_feedback_fn_records_feedback_on_attempt` (call feedback fn with task metric; assert `attempt.feedback` contains `"CPE Analysis"`), `test_feedback_fn_hook_sees_populated_feedback` (hook receives attempt with non-empty feedback and raw scalar_score), existing hook test still expects once.
  - In `tests/unit/test_gepa_bridge.py`: `test_abort_attempt_discards_current_without_completing`: begin, abort, `all_attempts == []`, subsequent `end_attempt` raises; `test_abort_attempt_without_begin_raises`.
  - In `tests/unit/test_gepa_pipeline.py` (mock `sys.modules["dspy"]` with a fake `dspy` module exposing `GEPA`, `Prediction`, `Module`, `Predict`, `Signature`, `Example`, `settings` with `trace`/`max_trace_size`, plus fake adapter/collector/config; follow existing `test_gepa_optimizer.py` mock style):
    - `test_pipeline_returns_recommended_from_significant_holdout`: fake GEPA returns optimized student whose predictor instructions are `"improved prompt"`; fake adapter `metric` gives 0 on baseline and 1 on candidate for 5 holdout cases -> `status == "recommended"`, `diff` contains `+improved prompt`, `holdout["p_value"] <= 1/32 + eps`, `gate["passed"] is True`, `constraints["violations"] == []`, callback `on_suggestion` receives the suggestion.
    - `test_pipeline_returns_no_change_when_gepa_keeps_seed`: optimized instructions equal baseline -> `status == "no_change"`, `diff == ""`, `gate["passed"] is False`.
    - `test_pipeline_rejects_constraint_violation`: candidate too long / protected phrase missing -> `status == "rejected"`, `"constraint"` in gate reasons, `gate["passed"] is False`.
    - `test_pipeline_rejects_no_significant_delta`: candidate score equal/below baseline on holdout -> `rejected`.
    - `test_pipeline_rejects_too_few_holdout_examples`: holdout length 4 with perfect candidate -> rejected with `"min_holdout"` reason.
    - `test_pipeline_never_passes_holdout_to_optimizer`: spy on `optimizer.compile` args / GEPA compile call -> `valset` is dspy valset from `valset` only, holdout inputs absent.
    - `test_pipeline_holdout_uses_no_trace_config`: fake adapter records `config` passed for holdout calls; assert `sample_rate == 0.0`, `capture_cost is False`, `async_mode is True`, `on_alert is None`, `exporter is None`.
    - `test_pipeline_adapter_receives_only_input_fields`: adapter records inputs; assert output field/gold label not present, only keys in `adapter.input_keys`.
    - `test_pipeline_works_without_traces_and_rationale_notes_none`: no trace records from attempts -> still returns suggestion; rationale mentions no traces/no CPE data (exact substring `"no conntrail traces"` lowercased or `"no traces"`), no exception from feedback/rationale.
    - `test_pipeline_holdout_adapter_exception_counts_zero`: adapter raises on one holdout input for candidate; holdout `candidate_errors == 1`, score counts it 0; suggestion still returned.
    - `test_pipeline_metrics_use_gepa_selected_prompt`: attempts include candidate `"other prompt"` with higher scalar_score and candidate `"improved prompt"` lower; suggestion metrics candidate correspond to `"improved prompt"` attempts; no fallback/substitution when selected prompt has zero attempts (means `None`, attempts 0).
    - `test_pipeline_rationale_contains_evidence`: with fake traces on attempts, rationale includes `Holdout`, `p=`, entropy/fragile summary, and recorded feedback excerpt.
    - `test_suggestion_pipeline_validates_splits_before_optimizer_construction`: overlapping holdout raises `ValueError` and fake dspy.GEPA not called.
  - In `tests/unit/test_gepa_adapter_predict.py`: use `pytest.importorskip("dspy")`; construct real `make_adapter_student` with a fake adapter and a `TraceCollector`/`ConntrailConfig`; call it inside `with dspy.context(trace=[]): pred = student(case="...")`; assert `pred.resolution == ...`, one trace tuple exists whose `t[0]` is `student.predictor` and `t[0].signature.equals(student.predictor.signature)`, and changing `student.predictor.signature = student.predictor.signature.with_instructions("new")` changes the instructions read by `adapter.run` on next call. Also assert an adapter exception calls `abort_attempt` (no stale `_current`, following attempt records cleanly).

- [ ] **Step 2: Run tests to verify failure**: `PYTHONPATH=src python -m pytest tests/unit/test_gepa_feedback.py tests/unit/test_gepa_bridge.py tests/unit/test_gepa_pipeline.py tests/unit/test_gepa_adapter_predict.py -q`.

- [ ] **Step 3: Implement schema/bridge/feedback changes**:
  - Add `feedback: str | None = None` to `PromptAttemptRecord` after existing fields (no serialization change needed; it's dataclass-only).
  - In `TraceCollector`, add `abort_attempt` under `self._lock`; raise `RuntimeError("abort_attempt called without a matching begin_attempt")` when none.
  - In `CPEFeedbackFunction.__call__`, compute final `feedback` (including `_correctness_note` when task metric) before calling `_on_attempt_scored`; set `latest.feedback = feedback`; keep raw `latest.scalar_score` behavior identical; return same `_result`.
  - Keep `_on_attempt_scored` firing exactly once on task-metric path.

- [ ] **Step 4: Implement `src/conntrail/gepa/pipeline.py`**:
  - `make_adapter_student` lazy-imports dspy, builds dynamic `dspy.Signature` from adapter fields; defines `AdapterPredict(dspy.Predict)` whose `forward(**kwargs)` reads `self.signature.instructions`, calls `collector.begin_attempt(instructions)`, runs `adapter.run(instructions, kwargs, config)` (kwargs already only input keys because signature input fields define accepted fields; pass a dict with exactly `adapter.input_keys` values), on exception calls `collector.abort_attempt()` and re-raises, otherwise calls `collector.end_attempt()` (no scalar score), builds `prediction = dspy.Prediction(**output)`, and appends `(self, dict(kwargs), prediction)` to `dspy.settings.trace` when trace is not None and `max_trace_size > 0` using the same pop-oldest behavior as `dspy.Predict._forward_postprocess`; returns prediction. Outer student module holds `self.predictor = AdapterPredict(signature)` and `forward(**inputs)` returns `self.predictor(**inputs)`.
  - Pipeline validation: construct `ConntrailConfig` base and replace with `async_mode=False`, `entropy_alert_threshold=0.0`, `sample_rate=1.0`; `validate_example_splits(trainset, valset, holdout, ...)`; validate `0 < alpha < 1` and `min_holdout >= 1`; convert trainset/valset dicts to `dspy.Example(**ex).with_inputs(*adapter.input_keys)`; metric bridge `lambda gold, pred: adapter.metric(gold.toDict(), dict(pred.items()))`.
  - Build `CPEGEPAOptimizer(student=None, trainset=dspy_trainset, valset=dspy_valset, task_metric_fn=metric_bridge, output_field=adapter.output_field, base_conntrail_config=config, gepa_kwargs=gepa_kwargs_with_default_num_threads_1, on_attempt_scored=on_attempt_scored, cost_weight=cost_weight)`; create student via `make_adapter_student(adapter, optimizer.collector, optimizer.conntrail_config, target.instructions)`; assign `optimizer.student = student`; call `optimized = optimizer.compile()`; read `candidate_prompt = optimized.predictor.signature.instructions`.
  - Holdout evaluator `_score_holdout(instructions, examples, adapter, eval_config)` returns `(score_list, error_count)` using only input fields, catches `Exception` per example -> score `0.0` + error count; eval config via `dataclasses.replace(optimizer.conntrail_config, sample_rate=0.0, async_mode=True, capture_cost=False, on_alert=None, exporter=None)`.
  - Attempt summaries `_summarize_attempts(attempts, prompt_text)` returning dict with keys `attempts`, `mean_task_score`, `mean_entropy`, `fragile_count`, `boundary_count`, `confident_count`, `dominant_attribution`, `total_input_tokens`, `total_output_tokens`, `mean_input_tokens`, `mean_output_tokens`, `mean_cost_usd`, `mean_latency_ms`; group only exact `prompt_candidate == prompt_text`; include trace-derived metrics and attempt telemetry fallbacks consistent with `PromptAttemptRecord` properties.
  - Gate/status: build constraints dict `{"settings": {...}, "violations": [...]}`; `holdout = paired_permutation_test(...)` augmented with `min_holdout`, `baseline_errors`, `candidate_errors`; gate reasons list (unchanged, constraints, `n < min_holdout`, delta <= 0, p >= alpha); status precedence `no_change` if candidate == baseline; else `recommended` if no violations and `n >= min_holdout` and `holdout["passed"]`; else `rejected`. For `no_change`, gate passed False with reason `"candidate is unchanged from baseline"`.
  - Build rationale string from holdout line, gate/constraint reasons/status, seed/candidate attempt summary lines when non-null, feedback excerpt from candidate attempt with non-empty `feedback` (first 300 chars), and explicit `"No Conntrail traces were available..."` when both summaries have no traces. Build diff with `build_unified_diff`; construct `PromptSuggestion` with UUID `suggestion_id`, given/generated `run_id`, UTC ISO `created_at`; call `on_suggestion(suggestion)` if set; return.
  - Export `SuggestionTask` (fields above) and `suggest_prompt`.

- [ ] **Step 5: Run tests to verify pass**: `PYTHONPATH=src python -m pytest tests/unit/test_gepa_feedback.py tests/unit/test_gepa_bridge.py tests/unit/test_gepa_pipeline.py tests/unit/test_gepa_adapter_predict.py -q` (all pass; real dspy probe included).

- [ ] **Step 6: Commit**:
  ```bash
  git add src/conntrail/gepa tests/unit/test_gepa_feedback.py tests/unit/test_gepa_bridge.py tests/unit/test_gepa_pipeline.py tests/unit/test_gepa_adapter_predict.py
  git commit -m "gepa: traced adapter student and prompt suggestion pipeline"
  ```

---

### Task 3: Collector persistence, suggestion API, and shared client

**Files:**
- Create: `src/conntrail_server/migrations/0005_gepa_suggestions.sql`
- Modify: `src/conntrail_server/store.py`, `src/conntrail_server/routes/gepa.py`, `src/conntrail_client/__init__.py`
- Test: `tests/unit/server/test_store.py`, `tests/unit/server/test_gepa_route.py`, `tests/unit/test_collector_client.py` (new)

**Interfaces:**
- Consumes: `PromptSuggestion.to_dict()` shape from Task 1/2 (`suggestion_id`, `run_id`, `target_name`, `baseline_prompt`, `suggested_prompt`, `diff`, `status`, `rationale`, `metrics`, `constraints`, `holdout`, `gate`, `created_at`).
- Produces:
  - Migration table `gepa_suggestions` per design with `suggestion_id` PK, `run_id`, `target_name`, `baseline_prompt`, `suggested_prompt`, `diff`, `status`, `rationale`, `metrics`/`constraints`/`holdout`/`gate` JSON text columns, `created_at`, and `idx_gepa_suggestions_run_id`.
  - `TraceStore.insert_gepa_suggestion(record: dict[str, Any]) -> str` (upsert on `suggestion_id`, defaults missing `created_at` to current UTC ISO string) and `TraceStore.list_gepa_suggestions(run_id: str) -> list[dict[str, Any]]` (insertion order, JSON decoded).
  - `POST /v1/gepa-suggestions` -> 201 `{"suggestion_id": ...}`; validates `status` enum and dict JSON fields; `GET /v1/gepa-suggestions?run_id=...` -> `{"run_id": ..., "suggestions": [...]}`; 404 when none for run_id; auth inherited from router.
  - `CollectorClient.get_gepa_suggestions(run_id: str) -> dict[str, Any] | None` (GET `/v1/gepa-suggestions`, returns None on 404, raises on other errors).

- [ ] **Step 1: Write failing tests**:
  - `tests/unit/server/test_store.py`: `test_insert_gepa_suggestion_round_trips_json_and_created_at`; `test_list_gepa_suggestions_filters_and_preserves_order`; `test_insert_gepa_suggestion_upserts_same_id` (same suggestion_id reinserted with different status/metrics -> one row updated); `test_list_gepa_suggestions_unknown_run_id_returns_empty`.
  - `tests/unit/server/test_gepa_route.py`: add `_suggestion_payload(...)` helper with all fields; `test_post_suggestion_returns_201_and_round_trips`; `test_get_suggestions_filters_by_run_id`; `test_get_suggestions_unknown_run_returns_404`; `test_post_suggestion_rejects_invalid_status` (422); `test_reposting_suggestion_updates_in_place`; `test_suggestions_require_api_key_when_enabled` (use similar auth fixture pattern from `test_auth.py` or set `COLLECTOR_API_KEY` and assert 401/200). Also assert response preserves nested JSON `metrics`/`constraints`/`holdout`/`gate`.
  - `tests/unit/test_collector_client.py`: monkeypatch `CollectorClient._get` with an `AsyncMock` returning a fake response with status 200/404; `test_get_gepa_suggestions_returns_body` asserts path `/v1/gepa-suggestions` and `run_id` param passed; `test_get_gepa_suggestions_returns_none_on_404`; `test_get_gepa_suggestions_raises_on_other_errors`.

- [ ] **Step 2: Run tests to verify failure**: `PYTHONPATH=src python -m pytest tests/unit/server/test_store.py tests/unit/server/test_gepa_route.py tests/unit/test_collector_client.py -q`.

- [ ] **Step 3: Implement migration and store**:
  - Add `0005_gepa_suggestions.sql` exactly as design (JSON columns `TEXT NOT NULL`, status `TEXT NOT NULL`, `created_at TEXT NOT NULL DEFAULT (datetime('now'))`).
  - Extend `TraceStore` with `_GEPA_SUGGESTION_COLUMNS` and JSON column set; `insert_gepa_suggestion` follows `insert_gepa_attempt` upsert pattern but also fills `created_at` with `datetime.now(UTC).isoformat()` when absent; decode JSON columns in `list_gepa_suggestions`; add `get_gepa_suggestions` alias? Keep only list per spec; method names exact above.

- [ ] **Step 4: Implement routes and client**:
  - In `routes/gepa.py`, add Pydantic models `GepaSuggestionIn` (all fields; `created_at: str | None = None`; `status: Literal["recommended", "rejected", "no_change"]`; dict fields `dict[str, Any]`), `GepaSuggestionIngestResponse`, `GepaSuggestionOut` (same plus required `created_at: str`), `GepaSuggestionListResponse`; `to_store_dict()`; endpoints as above. Keep existing attempt routes untouched.
  - Add `CollectorClient.get_gepa_suggestions` in `src/conntrail_client/__init__.py` mirroring `get_gepa_attempts`.

- [ ] **Step 5: Run tests to verify pass**: `PYTHONPATH=src python -m pytest tests/unit/server/test_store.py tests/unit/server/test_gepa_route.py tests/unit/test_collector_client.py -q` (all pass).

- [ ] **Step 6: Commit**:
  ```bash
  git add src/conntrail_server/migrations/0005_gepa_suggestions.sql src/conntrail_server/store.py src/conntrail_server/routes/gepa.py src/conntrail_client/__init__.py tests/unit/server/test_store.py tests/unit/server/test_gepa_route.py tests/unit/test_collector_client.py
  git commit -m "collector: persist and expose GEPA prompt suggestions"
  ```

---

### Task 4: Dashboard suggestion panel on the before/after page

**Files:**
- Modify: `src/conntrail_dashboard/routes.py`, `src/conntrail_dashboard/templates/before_after.html`, `src/conntrail_dashboard/static/style.css`
- Test: `tests/unit/dashboard/test_before_after.py`

**Interfaces:**
- Consumes: `CollectorClient.get_gepa_suggestions(run_id)` and suggestion payload fields from Task 3; existing `_candidate_summary`, `_select_best`, `_attempt_summary`, `_delta`.
- Produces: `before_after` context includes `suggestions: list[dict[str, Any]]`; template shows suggestion cards above existing seed/best when present; suggestion-only runs show the panel plus a "no attempt records were persisted" note instead of the old error; no-suggestion runs render exactly as before.

- [ ] **Step 1: Write failing tests** in `tests/unit/dashboard/test_before_after.py`:
  - Update `FakeCollectorClient` to accept `gepa_suggestions: dict[str, dict[str, Any]] | None = None` and implement `async get_gepa_suggestions(run_id)`; constructor `client_with(gepa_runs=None, suggestions=None)` keeps existing calls working.
  - `_suggestion(...)` helper with status, diff, rationale, holdout, gate, constraints, metrics.
  - `test_renders_recommended_suggestion_panel`: run + suggestion -> body contains `"Suggested improvement"`, status `"recommended"`, target name, diff lines (`"-Old"`/`"+New"`), rationale, `"p="`/alpha/holdout values, seed/best cards still present.
  - `test_renders_rejected_and_no_change_suggestions`: reject reason and `"no_change"` badge visible; `no_change` with empty diff doesn't break.
  - `test_suggestion_only_run_shows_panel_and_note`: `gepa_runs` has `{"attempts": []}` or None but suggestions exist -> 200, suggestion panel rendered, note contains `"No attempt records were persisted"` (case-insensitive), not the old `"no recorded attempts"` error.
  - `test_suggestion_html_escapes_diff_and_rationale`: suggestion diff/prompt containing `<script>alert(1)</script>` is escaped (`&lt;script&gt;`) and raw `<script>alert` absent.
  - `test_no_suggestions_preserves_existing_error_behavior`: existing `test_run_with_no_attempts_shows_error` and no-run tests still pass (no suggestions + no attempts -> old errors).

- [ ] **Step 2: Run tests to verify failure**: `PYTHONPATH=src python -m pytest tests/unit/dashboard/test_before_after.py -q`.

- [ ] **Step 3: Implement dashboard route and template**:
  - In `before_after`, fetch `suggestions_data = await _collector(request).get_gepa_suggestions(run_id)` alongside attempts when `run_id` set; tolerate missing method/None suggestions; set context `suggestions = suggestions_data.get("suggestions", []) if suggestions_data else []`.
  - Error logic: if no run_id -> lookup prompt as before; if `data is None and not suggestions` -> `"No GEPA run found"`; if not attempts and not suggestions -> `"This run has no recorded attempts."`; if suggestions and no attempts -> set `suggestion_only=True`; if attempts exist -> existing candidate/delta computation unchanged.
  - In `before_after.html`, after run summary / before seed cards, render `{% if suggestions %}` panel; for each suggestion show status badge, target, run_id, created_at, `<pre class="prompt-preview suggestion-diff">{{ s.diff }}</pre>`, rationale paragraph, holdout metrics (`n`, means, delta, p-value, alpha, errors), gate reasons, constraint violations, candidate/seed attempt metrics when not none. If `suggestion_only` show note. Guard existing `elif seed and best` block so suggestion-only case renders suggestion without falling into "Enter a run_id" else. Keep all current markup/strings for existing tests.
  - Add minimal CSS in `src/conntrail_dashboard/static/style.css` for `.suggestion-panel`, `.suggestion-card`, status badges, `.suggestion-diff` (wrap long lines, monospace, mobile-safe), `.suggestion-meta`.

- [ ] **Step 4: Run tests to verify pass**: `PYTHONPATH=src python -m pytest tests/unit/dashboard/test_before_after.py -q` plus existing dashboard tests `tests/unit/dashboard -q`.

- [ ] **Step 5: Commit**:
  ```bash
  git add src/conntrail_dashboard tests/unit/dashboard/test_before_after.py
  git commit -m "dashboard: show GEPA prompt suggestions on before/after"
  ```

---

### Task 5: `conntrail suggest` CLI with harness, local output, and collector posting

**Files:**
- Modify: `src/conntrail/cli.py`
- Test: `tests/unit/test_cli.py`

**Interfaces:**
- Consumes: `SuggestionTask`, `PromptSuggestionPipeline`, `PromptSuggestion` from Task 2; `load_harness` from `conntrail.fixtures`; existing `MakeCollector`-style poster not required; uses `httpx` (base dependency).
- Produces:
  - `conntrail suggest --harness module:callable [--out PATH] [--diff-out PATH] [--collector-url URL] [--collector-api-key KEY] [--run-id ID] [--alpha FLOAT] [--min-holdout INT] [--max-metric-calls INT] [--cost-weight FLOAT]`
  - Harness callable returns a `SuggestionTask` (Task 2). CLI overrides `task.alpha`/`task.min_holdout`/`task.cost_weight` only when corresponding flags are passed; `--max-metric-calls` sets `gepa_kwargs["max_metric_calls"]` (copy dict, do not mutate shared default unexpectedly); generates `run_id` UUID if not passed.
  - Writes JSON suggestion to `--out` (default `conntrail-suggestion.json`, parent dirs created) and diff text to `--diff-out` (default `conntrail-suggestion.diff`); prints status line; exit 0 recommended, 1 rejected/no_change, 2 harness/validation/pipeline errors with message to stderr.
  - If `--collector-url` set: builds synchronous attempt poster using `run_id` (payload matching `/v1/gepa-attempts`: run_id, attempt_id, prompt_candidate, scalar_score, traces `t.to_dict()`, token_usage, cost_usd `attempt.total_cost_usd`, latency_ms `attempt.mean_latency_ms`) passed as `on_attempt_scored`, and POSTs suggestion JSON to `/v1/gepa-suggestions` with `X-API-Key` when key set; `httpx.HTTPError` logs warning only.

- [ ] **Step 1: Write failing tests** in `tests/unit/test_cli.py`:
  - Add module-level fake harness functions in test file returning a `SuggestionTask` built with a small fake adapter and dummy splits (no actual dspy needed if pipeline is monkeypatched) and fake `PromptSuggestion` objects; use `monkeypatch` on `conntrail.gepa.PromptSuggestionPipeline` or patch `sys.modules` as appropriate. Because CLI lazily imports inside `_cmd_suggest`, monkeypatch `conntrail.gepa.PromptSuggestionPipeline` after importing `conntrail.gepa`.
  - `test_suggest_recommended_writes_json_and_diff_and_exits_zero`: fake pipeline `.run()` returns recommended suggestion; assert `rc == 0`, JSON contains status/prompt/diff, diff file contains `+new`, stdout mentions recommended.
  - `test_suggest_rejected_exits_one` and `test_suggest_no_change_exits_one`: status rejected/no_change -> rc 1; files still written.
  - `test_suggest_harness_error_returns_two`: harness raises / returns invalid object -> rc 2, stderr contains error, no traceback crash.
  - `test_suggest_invalid_input_returns_two`: malformed harness target missing `:` -> rc 2.
  - `test_suggest_posts_attempts_and_suggestion_when_collector_url_set`: monkeypatch `httpx.post` capture calls; fake pipeline triggers `on_attempt_scored(fake_attempt)` and returns suggestion; assert one POST to `/v1/gepa-attempts` with run_id/attempt fields/trace dict and one POST to `/v1/gepa-suggestions` with suggestion dict, `X-API-Key` header when key set.
  - `test_suggest_collector_failure_still_writes_local_output`: `httpx.post` raises `httpx.ConnectError`; rc still 0 for recommended, JSON/diff written, warning logged/captured (use `caplog` or stderr/capsys; choose `logger.warning` captured by caplog).
  - `test_suggest_overrides_task_options`: fake task with alpha/min_holdout/cost_weight/gepa_kwargs; CLI flags override passed to pipeline constructor; assert spy call kwargs.

- [ ] **Step 2: Run tests to verify failure**: `PYTHONPATH=src python -m pytest tests/unit/test_cli.py -q`.

- [ ] **Step 3: Implement CLI subcommand**:
  - Add parser `suggest` with options above; set `func=_cmd_suggest`; keep `fixtures`/`gate`/`report` unchanged.
  - `_cmd_suggest(args)`: lazy import `PromptSuggestionPipeline`, `SuggestionTask`, `PromptSuggestion` from `conntrail.gepa`; call `load_harness(args.harness)()` inside try/except `Exception` -> print `conntrail suggest failed: ...` to stderr return 2; validate isinstance `SuggestionTask`; build kwargs, `run_id = args.run_id or str(uuid.uuid4())`; collector poster closure if `args.collector_url`; pipeline = `PromptSuggestionPipeline(...)`; `suggestion = pipeline.run()`; write files via `Path`; post suggestion if collector URL; print status; return exit code mapping.
  - Poster helper uses `httpx.post(url, json=payload, headers=headers, timeout=10.0)` and `response.raise_for_status()`; catches `httpx.HTTPError` and `logger.warning("conntrail: failed to persist gepa %s: %s", kind, exc)`; suggestion post uses `suggestion.to_dict()`.
  - Ensure `--alpha`/`--min_holdout`/`--cost-weight` default `None` so task values are preserved; `--max-metric-calls` default `None`; when set, make a shallow copy of `task.gepa_kwargs or {}` and set key (do not rely on task default None).

- [ ] **Step 4: Run tests to verify pass**: `PYTHONPATH=src python -m pytest tests/unit/test_cli.py -q` (all pass, existing CLI tests still pass).

- [ ] **Step 5: Commit**:
  ```bash
  git add src/conntrail/cli.py tests/unit/test_cli.py
  git commit -m "cli: add conntrail suggest prompt-improvement command"
  ```

---

### Task 6: Example harness, integration check, and documentation

**Files:**
- Create: `examples/gepa/suggest_policy.py`, `examples/gepa/policy_prompt.txt`
- Test: `tests/unit/examples/test_suggest_policy.py` (new, lightweight), `tests/integration/test_gepa_suggestions_live.py` (optional gated live)
- Modify: `README.md`, `docs/TESTING.md`, `AGENTS.md` (brief gotcha note only if useful)

**Interfaces:**
- Consumes: `SuggestionTask`, `PromptTarget`, `PromptConstraints`, `PromptAdapter`, `make_lm`/`POLICY_TRAINSET` from `examples/gepa`, `conntrail` config/interceptor.
- Produces: `examples.gepa.suggest_policy:build_task` returning a fully wired `SuggestionTask` for the existing policy decision; prompt baseline read from `examples/gepa/policy_prompt.txt` containing the weak seed text `"Choose the best resolution action for this customer support case."`; deterministic train/val/holdout split (50%/25%/25% via list slices `len // 2`, `len // 4`, remainder, asserting each split non-empty, holdout >=5, and inputs disjoint); adapter wraps `PolicyRouter` via `NodeInterceptor` with the passed `ConntrailConfig` so traces are captured; configures dspy LM from `CONNTRAIL_GEPA_STUDENT_MODEL`/`make_lm` conventions and supplies reflection LM in `gepa_kwargs`; target constraints `PromptConstraints(max_chars=2000, max_growth=0.5)`.

- [ ] **Step 1: Write example and test**:
  - `examples/gepa/policy_prompt.txt`: weak-seed policy prompt text (dash-free if copy conventions apply; this is not site copy, but keep simple prose with the six actions named).
  - `examples/gepa/suggest_policy.py`: implement adapter `PolicyPromptAdapter` with `input_keys = ("case",)`, `output_field = "resolution"`, `metric` exact match on `resolution`; `run` uses `PolicyRouter(instructions=instructions)` under `dspy.context(lm=self.lm)` inside an async/sync `NodeInterceptor` with `node_id="resolve_case"`, `config=config`, `input_key="case"`, `route_key="resolution"`, `asyncio.run(...)`, returns `{"resolution": ...}`; `split_examples(examples)` deterministic slicing; `build_task()` reads env models via `run_live` helpers/`make_lm`, configures dspy, constructs `ConntrailConfig(contrast_model=..., sample_rate=1.0, entropy_alert_threshold=0.0, async_mode=False)`, returns `SuggestionTask(...)`. Keep import-time side-effect free; `build_task()` is the CLI harness entry point; module can also expose `if __name__ == "__main__"` convenience? Use CLI docs instead; optional `main` that prints how to run. Ensure missing env keys raise clear RuntimeError (like `run_live.py`).
  - `tests/unit/examples/test_suggest_policy.py`: `pytest.importorskip("dspy")`; import module (should not require API keys); test `split_examples` yields disjoint, non-empty train/val/holdout with >=5 holdout and deterministic; test `PolicyPromptAdapter.metric` exact-match/case normalization behavior consistent with `PolicyRouter` (normalize output lower/space->underscore or adapter output already normalized; test expected). Avoid calling `build_task()` without env keys; monkeypatch env/model factory if needed for a build test with fake LM or skip; keep test lightweight.
  - `tests/integration/test_gepa_suggestions_live.py`: opt-in double-marked `@pytest.mark.integration` + `@pytest.mark.slow`, autouse skip via `live_llm_available()`; uses env models (`CONNTRAIL_GEPA_STUDENT_MODEL`/`REFLECTION_MODEL`/contrast) and calls `examples.gepa.suggest_policy.build_task` with small `max_metric_calls` (`gepa_kwargs["max_metric_calls"] = 8` or task builder override); runs `PromptSuggestionPipeline` and asserts returned `PromptSuggestion` has a valid status, target name, and holdout n==len(holdout); no assertion that status is recommended (live result may vary).

- [ ] **Step 2: Run unit tests + import check**: `PYTHONPATH=src python -m pytest tests/unit/examples/test_suggest_policy.py -q`; `PYTHONPATH=src python -c "import examples.gepa.suggest_policy as m; print(callable(m.build_task))"`; optional integration test skipped without live LLM.

- [ ] **Step 3: Update docs**:
  - `README.md`: update `conntrail.gepa` row/CPE-GEPA section to document GEPA suggestion pipeline (`PromptTarget`/`PromptAdapter`/`PromptSuggestionPipeline`), holdout gate, never auto-applies, `conntrail suggest --harness ...` usage, collector `/v1/gepa-suggestions`, dashboard suggestion panel; mention existing `run_live.py` remains.
  - `docs/TESTING.md`: add suggestion unit test coverage + manual CLI/dashboard verification steps (run example harness with collector + dashboard before/after; check suggestion panel, exit codes, no auto-apply).
  - `AGENTS.md`: add concise gotcha(s) if needed: suggestions are recommendations only; holdout must never pass to GEPA; `dspy` lazy import; migration 0005; dashboard suggestion-only behavior.

- [ ] **Step 4: Full verification**:
  - `PYTHONPATH=src python -m pytest tests/unit -m "not integration" -q` (all pass)
  - `ruff check .` (clean)
  - `PYTHONPATH=src python -m pytest tests/unit/dashboard tests/unit/server/test_gepa_route.py tests/unit/test_cli.py -q`.

- [ ] **Step 5: Commit**:
  ```bash
  git add examples/gepa/suggest_policy.py examples/gepa/policy_prompt.txt tests/unit/examples/test_suggest_policy.py tests/integration/test_gepa_suggestions_live.py README.md docs/TESTING.md AGENTS.md
  git commit -m "docs: GEPA prompt-improvement suggestions example and docs"
  ```
