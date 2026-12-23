# GEPA graduation from experimental to supported (opt-in, human-reviewed)

Date: 2026-12-23
Status: Proposed (awaiting approval)
Size: Project (GEPA cost telemetry, provenance/versioning, E2E contract tests, docs, website label flip)

## Intent and why

CPE-GEPA prompt suggestions are implemented, unit-tested, and have passed frozen-holdout
gates in external trials on `2FastLabs/agent-squad` and `openai/openai-cs-agents-demo`.
The repository still labels the path "experimental" in the website footer, trials page,
compare table, and `demo/site/README.md`.

This project defines the concrete graduation contract for calling the feature
**supported (opt-in, human-reviewed)** instead of experimental. It does not add new
optimization algorithms, auto-application, runtime prompt mutation, multi-prompt
optimization, or session mining.

## Graduation definition

GEPA is considered **supported (opt-in, human-reviewed)** when all of these are true:

1. The public API is explicitly named and stable for this release:
   `CPEGEPAOptimizer`, `PromptSuggestionPipeline`, `SuggestionTask`, `PromptTarget`,
   `PromptConstraints`, `PromptAdapter`, `PromptSuggestion`, `suggest_prompt`, and
   `make_adapter_student` are exported from `conntrail.gepa`; base `conntrail` imports
   and CLI still work without `dspy` installed.
2. Cost telemetry works for non-LangChain students: a `PromptAdapter` can report token
   and USD usage for a rollout, `PromptSuggestionPipeline` stamps it onto
   `PromptAttemptRecord`, and `cost_weight` / feedback use it without relying on the
   LangChain callback.
3. Every suggestion artifact carries a versioned schema and a reproducible run manifest:
   dataset split sizes, canonical SHA-256 digests of each split, gate settings, budget,
   target/input/output names, and reflection model name. No secret values are stored.
4. The suggestion contract is proven end to end: a scripted deterministic real-DSPy run
   reaches `recommended`; suggestion artifacts round-trip through the collector,
   dashboard, and CLI; live integration tests are stronger than "returns one of three
   statuses"; and malformed optimizer outputs fail clearly.
5. Supported model transports are documented and tested with mocked transports:
   OpenRouter, Anthropic, and local OpenAI-compatible servers via DSPy's native `lm15`
   engine, with no LiteLLM requirement. A live smoke test is available for configured
   providers.
6. A dedicated support guide documents installation, provider setup, cost accounting,
   gate semantics, artifact review, known limitations, and the no-auto-apply contract.
7. GEPA-specific user-facing surfaces no longer use the word "Experimental"; they use
   **opt-in, human-reviewed** (or `Opt-in`) consistently.

## Support label copy (exact)

- Footer status on every site page:
  `<strong>Opt-in:</strong> traces feeding prompt optimization. <a href="trials.html">External trials</a>`
  (compact footer on `live.html`: `Opt-in: traces feeding prompt optimization → external trials`).
- `trials.html` lead contract: starts with `Opt-in: traces feeding prompt optimization.`
  and keeps the sentence that suggestions are reviewable artifacts and never auto-applied.
- `compare.html` "Evals & prompt optimization" cell:
  `<span class="c-yes">Yes</span> (opt-in, human-reviewed CPE-GEPA suggestions)`.
- `demo/site/README.md` constraint:
  `The improvement loop (CPE-GEPA) is opt-in and human-reviewed — one footer link
  (trials.html), never in the pitch, pricing, or demo flow.`
- Root `README.md` prompt-suggestions section begins with:
  `**Support status:** supported opt-in path, human-reviewed. Suggestions are artifacts
  and never auto-applied.`

## Non-goals / boundaries

- No change to the package-level `Development Status :: 3 - Alpha` classifier; this
  graduates the GEPA feature status, not the whole 0.1.0 package.
- No auto-apply, no file writes to target prompts, no commits/PRs/deploys, no runtime
  prompt hot-swapping.
- No new optimizer or replacement of `dspy.GEPA`.
- No new required base dependency; `dspy` remains behind `conntrail[gepa]`.
- No changes to the core tracing/measurement behavior.
- No change to existing frozen trial artifacts; old artifacts remain valid inputs via
  `PromptSuggestion.from_dict` defaults.

## Design

### 1. Adapter usage/cost reporting

`PromptAdapter` gains an optional `last_usage` attribute with this shape (all keys
optional, unknown keys ignored, non-numeric values ignored):

```python
last_usage: dict[str, Any] | None = {
    "input_tokens": int,
    "output_tokens": int,
    "cached_input_tokens": int,
    "cost_usd": float,
    "latency_ms": float,
}
```

- Adapters reset `last_usage = None` at the start of `run()` and set it after a
  successful call. The shape is compatible with `PromptAttemptRecord.token_usage` plus
  separate `cost_usd` / `latency_ms` fields.
- `make_adapter_student` copies recognized int/float fields from `adapter.last_usage`
  onto the completed `PromptAttemptRecord` after `collector.end_attempt()` (a copy, not
  a shared reference). If `last_usage` is absent or malformed, the attempt keeps `None`
  fields and the run continues.
- `examples/gepa/suggest_policy.py::PolicyPromptAdapter` wraps its `NodeInterceptor`
  run in `dspy.utils.usage_tracker.track_usage()` and sets `last_usage` using the same
  summary/cost helpers as `run_live.py`, covering the hot path and 4 divergence re-runs.
- `PromptAttemptRecord` token/cost summaries in `PromptSuggestion.metrics` become
  populated when adapters report usage, so `cost_weight` and feedback cost guidance work
  for non-LangChain students.

### 2. Suggestion schema v1 + run manifest

In `src/conntrail/gepa/suggestions.py`:

- `SUGGESTION_SCHEMA_VERSION = "1"`.
- `build_run_manifest(*, target_name, input_keys, output_field, trainset, valset,
  holdout, constraints, alpha, min_holdout, cost_weight, gepa_kwargs) -> dict[str, Any]`
  returns a JSON-serializable dict with:
  - `schema_version`: `"1"`, `conntrail_version`: `conntrail.__version__`
  - `target_name`, `input_keys`, `output_field`
  - `split_sizes`: `{"trainset": n, "valset": n, "holdout": n}`
  - `split_sha256`: each split's SHA-256 over canonical JSON
    (`json.dumps(rows, sort_keys=True, separators=(",", ":"), default=str)`)
  - `constraints`: `{"max_chars": ..., "max_growth": ..., "protected": [...], "allow_empty": ...}`
  - `gate`: `{"alpha": alpha, "min_holdout": min_holdout}`
  - `cost_weight`: float
  - `budget`: the JSON-safe subset of `gepa_kwargs` with keys in
    `("max_metric_calls", "max_full_evals", "auto", "num_threads",
    "reflection_minibatch_size", "use_merge", "skip_perfect_score")` when present
  - `reflection_model`: `getattr(gepa_kwargs.get("reflection_lm"), "model", None)`
- `PromptSuggestion` gains `schema_version: str = SUGGESTION_SCHEMA_VERSION` and
  `manifest: dict[str, Any] = field(default_factory=dict)` at the end of its fields;
  `__post_init__` requires non-empty `schema_version` and dict `manifest`. `from_dict`
  accepts legacy payloads missing both fields (defaults apply) and rejects unknown
  statuses / wrong types.
- `PromptSuggestionPipeline.run()` builds the manifest from the effective pipeline
  settings (including defaults applied to `gepa_kwargs`) and puts it on the returned
  suggestion.
- Collector persists both fields: new migration
  `src/conntrail_server/migrations/0006_suggestion_provenance.sql` adds
  `schema_version TEXT NOT NULL DEFAULT '1'` and `manifest TEXT NOT NULL DEFAULT '{}'`
  to `gepa_suggestions`. Store columns/JSON columns, route request/response models, and
  dashboard rendering are updated; old payloads without the fields default to `"1"`/`{}`.
- `before_after.html` shows `schema v<version>` in the suggestion meta and a compact
  manifest line when present (split sizes, first 12 chars of each digest, reflection
  model, budget). All manifest values are HTML-escaped by Jinja.

### 3. Tests and operational hardening

- Scripted deterministic real-DSPy test: with `pytest.importorskip("dspy")`, a fake
  adapter whose baseline prompt fails all 5 holdout cases and whose improved prompt
  passes all 5, plus a scripted instruction proposer returning `"improved prompt"`,
  must produce `status == "recommended"`, holdout delta `1.0`, exact p `1/32`, zero
  violations, populated manifest hashes, and leave the baseline prompt constant unchanged.
- Strengthen `tests/integration/test_gepa_suggestions_live.py`: assert gate/status
  consistency, manifest presence, and that `examples/gepa/policy_prompt.txt` bytes are
  unchanged after the run.
- End-to-end unit test with collector `TestClient`: `suggestion.to_dict()` posted to
  `/v1/gepa-suggestions`, fetched via `GET /v1/gepa-suggestions?run_id=...`, then rendered
  on the dashboard `/before-after` page with status, diff, schema version, and manifest.
- Pipeline hardening: if `optimizer.compile()` returns an object without a string
  `predictor.signature.instructions`, raise `RuntimeError("GEPA returned an optimized
  program without predictor instructions")` rather than an `AttributeError`; exceptions
  propagate (CLI maps to exit 2) and `on_suggestion` is not called.
- Provider transport tests: `make_lm` tests cover missing-key errors, unsupported path
  behavior, and that no path imports `litellm`; new
  `tests/integration/test_gepa_provider_smoke.py` (skipped unless
  `CONNTRAIL_GEPA_SMOKE_MODEL` is set) calls `make_lm(...)` with a tiny prompt and
  asserts a non-empty completion.

### 4. Documentation and label flip

- Create `docs/GEPA.md` covering: support status, install extra, public API surface,
  providers table (OpenRouter, Anthropic, local OpenAI-compatible; native `lm15`; no
  LiteLLM), adapter contract including `last_usage`, cost accounting and `cost_weight`,
  gate math/status meanings, schema v1 + manifest, review workflow/no auto-apply,
  limitations (offline single prompt, holdout size/power, nondeterminism, provider
  requirements), and a runnable `conntrail suggest` example.
- Update root `README.md` support status line and link to `docs/GEPA.md`; update
  `docs/TESTING.md` with the new test commands/verified results; update `AGENTS.md`
  bullets for `last_usage`, schema v1/manifest, and support status.
- Flip website labels exactly as specified in "Support label copy": all page footers,
  `trials.html`, `compare.html`, `demo/site/README.md`. Keep the existing constraint that
  GEPA stays out of the main pitch/pricing/demo flow and keeps one footer link.
