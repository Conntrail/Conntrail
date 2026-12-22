# GEPA prompt-improvement suggestions

Date: 2026-12-22
Status: Proposed (awaiting approval)
Size: Project (GEPA suggestion pipeline + persistence/API + dashboard + CLI/example + tests)

## Intent and why

Conntrail already measures routing stability and cost, and has a GEPA path
(`CPEGEPAOptimizer`) that evolves a dspy student's instructions using Conntrail
trace feedback. What it lacks is the thing a professional team actually wants
from that loop on top of an existing agent codebase: a concrete, reviewed
suggestion for how to improve the instructions that shape the agent's decision.

Hermes' self-evolution model provides the shape: point at a text artifact,
evaluate it on a frozen dataset, let GEPA reflect on failures and propose
edits, gate candidates on constraints and unseen examples, and hand the human
a candidate with a diff and evidence instead of silently changing the code.
This design extends Conntrail's existing CPE-GEPA path with that suggestion
layer. It does not replace measurement, findings, `CPEGEPAOptimizer`, the
existing `run_live.py` example, or the before/after dashboard view.

## Approaches considered

1. **Suggestion pipeline on top of `CPEGEPAOptimizer` (picked).** Add a
   prompt target, a codebase agent adapter, a held-out evaluation/gate stage,
   and a structured suggestion artifact. Reuse the existing optimizer,
   `TraceCollector`, `CPEFeedbackFunction`, attempt persistence and dashboard.
   Surface the suggestion through the collector API, dashboard, CLI and a
   runnable example. Never auto-apply.
2. **Dashboard-only suggestion from current runs.** Derive a suggestion card
   from already-persisted GEPA attempts. Smallest change, but cannot target an
   arbitrary codebase prompt with its own runner, and has no holdout gate or
   constraint check.
3. **Standalone Hermes-style evolution CLI/repo.** A separate command that
   discovers prompt/tool files in a repo, builds datasets, runs GEPA, applies
   gates and emits PRs. Larger surface; duplicates the GEPA integration before
   the core suggestion contract exists. Deferred.

The user picked approach 1 only.

## Goals

- Extend `conntrail.gepa` with a reusable suggestion pipeline that takes:
  - a `PromptTarget` (baseline instructions text + optional size/content
    constraints), and
  - a `PromptAdapter` that runs the existing agent (with candidate
    instructions injected) on one example and returns its output, and uses the
    provided `ConntrailConfig` so Conntrail traces are captured when the agent
    is instrumented.
- Reuse `CPEGEPAOptimizer` / `dspy.GEPA` (no native rewrite of GEPA) with
  `CPEFeedbackFunction` so entropy, stability, attribution, correctness and
  cost signals drive candidate evolution.
- Evaluate the seed instructions and the GEPA-selected candidate on a frozen
  holdout set that GEPA never optimizes on, and apply a fail-closed gate:
  changes must be non-trivial, satisfy constraints, improve mean holdout score,
  and pass a paired permutation test.
- Produce a `PromptSuggestion` artifact containing the proposed prompt, a
  unified diff against the baseline, evidence-based rationale, before/after
  metrics, constraint results, and gate/status details. Never write the
  target file or mutate the user's code.
- Persist suggestions in the collector next to GEPA attempts, expose them
  through GET/POST API routes, and render them on the existing dashboard
  before/after page.
- Add a CLI entry point (`conntrail suggest`) using the same `module:callable`
  harness convention as `conntrail fixtures`, plus an example integration so
  the feature can be exercised end to end.
- Keep all existing behavior and public APIs backward compatible; existing
  unit tests must continue to pass unchanged except where new optional fields
  are asserted.

## Non-goals / anti-goals / boundaries

- No replacement of measurement, trace analysis, cost findings, `run_live.py`
  or the existing before/after page. Suggestions are additive.
- No automatic application: no file writes to the user's target, no git
  commits, no PR creation, no deployment, no mutation of agent instructions.
- No code evolution, no AST/source-file discovery of arbitrary prompt formats,
  no synthetic dataset generation, and no session/trace mining in this pass.
  The harness/caller reads the prompt text from the existing codebase and
  supplies examples.
- No native reimplementation of the GEPA search algorithm, no migration off
  dspy, and no new provider/model dependency stack.
- No multi-prompt/joint-component optimization; one target instruction text
  per run.
- No changes to the marketing website/live demo.
- Suggesting is offline optimization against a frozen dataset; no auto-tuning
  at runtime and no prompt hot-swapping into active sessions.

## Design

### 1. Library layer (`src/conntrail/gepa/`)

New module(s) exported from `conntrail.gepa` (dspy stays lazily imported so the
base SDK/CLI import path remains light).

#### `PromptTarget` and `PromptConstraints`

```python
@dataclass(frozen=True)
class PromptConstraints:
    max_chars: int | None = None          # absolute cap on candidate text
    max_growth: float | None = None       # e.g. 0.25 = at most +25% vs baseline
    protected: tuple[str, ...] = ()       # literal phrases that must remain
    allow_empty: bool = False             # candidates must be non-empty

@dataclass(frozen=True)
class PromptTarget:
    name: str                             # e.g. "support_router.instructions"
    instructions: str                     # current/baseline prompt text
    constraints: PromptConstraints = field(default_factory=PromptConstraints)
```

Constraint checks (pure function, `constraint_violations(candidate, baseline,
constraints) -> list[str]`):

- candidate must be non-empty (and not only whitespace) unless `allow_empty`;
- must differ from baseline (same text is reported as no-change before the
  gate, not as a violator, so `no_change` is not confused with `rejected`);
- `len(candidate) <= max_chars` when set;
- `len(candidate) <= len(baseline) * (1 + max_growth)` when set;
- every literal in `protected` appears in the candidate;
- no constraint check mutates or repairs the candidate; violations make the
  suggestion `rejected` with reasons instead of silently rewriting it.

`max_growth` is validated at construction (`>= 0`). `PromptTarget` validation
rejects an empty `name`.

#### `PromptAdapter` protocol

A small protocol the user implements against their existing agent codebase:

```python
class PromptAdapter(Protocol):
    input_keys: tuple[str, ...]      # example fields passed to the agent
    output_field: str                # field returned in the output dict
    def run(self, instructions: str, inputs: dict[str, Any],
            config: ConntrailConfig) -> dict[str, Any]: ...
    def metric(self, gold: dict[str, Any], output: dict[str, Any]) -> float: ...
```

- `run` receives the candidate instructions and only the input fields from an
  example (never the gold label), plus the `ConntrailConfig` to use for
  Conntrail instrumentation (`NodeInterceptor(..., config=config)` or
  equivalent). The caller injects `instructions` into its existing prompt
  construction; the pipeline does not parse or edit source files.
- `run` returns one or more plain output fields; `output_field` is the field
  the default metric compares.
- `metric` returns a scalar score for one example (default: exact match on
  `output_field`, `1.0`/`0.0`; custom metrics may return fractional scores).
  `metric` is called with the full gold example dict and the output dict.
  Exceptions from `run` on holdout evaluations count as score `0.0` and are
  noted in the suggestion evidence; exceptions during GEPA evaluation follow
  dspy's normal behavior.
- If the adapter does not trace with `config`, the run still works using task
  score/cost-less feedback (`cpe_feedback` will report no traces). When it is
  instrumented, `TraceCollector` captures real traces and CPE feedback
  automatically.

A small validation helper checks examples: non-empty splits, required
`input_keys` present, `output_field` present in gold, and no shared input rows
across trainset/valset/holdout (canonicalized by the input values). Invalid
splits raise `ValueError` before any model call.

#### Traced instruction student

Build a dspy module class via a factory closure around
`TraceCollector`/`ConntrailConfig`/adapter, following the existing
`make_traced_router_class` pattern so dspy's per-candidate deep copies cannot
fork the collector lock/config:

- Use an `AdapterPredict(dspy.Predict)` subclass as the student's mutable
  predictor: its signature is built from the adapter's input keys and output
  field and initialized with `target.instructions`. Its `forward(**inputs)`
  does not call an LM; it reads `self.signature.instructions`, opens/closes a
  `TraceCollector` attempt around `adapter.run(instructions, inputs, config)`,
  returns `dspy.Prediction(**output)`, and records a dspy trace tuple
  `(self, inputs, prediction)` in `dspy.settings.trace` using the same
  max_trace_size guard as `dspy.Predict._forward_postprocess`.
- The trace tuple is required, not optional: dspy.GEPA's
  `DspyAdapter.make_reflective_dataset` filters captured traces for entries
  whose predictor signature equals the candidate's predictor signature. A
  holder `Predict` that was never invoked would yield zero reflective examples
  and GEPA would never propose an edit. With the subclass, `self.predictor` is
  a real `dspy.Predict` instance found by `named_predictors()`, is mutated by
  `build_program` via `signature.with_instructions(...)`, and is actually
  invoked by the student wrapper's `forward(**inputs)`, so both evaluation
  traces and `CPEFeedbackFunction` feedback map correctly. If the adapter
  raises, abort/close the attempt cleanly before re-raising.
- The outer student module's `forward(**inputs)` simply calls
  `self.predictor(**inputs)`. The optimized module returned by dspy.GEPA
  exposes the selected final instructions via
  `optimized.predictor.signature.instructions`; that text is the candidate in
  the suggestion.
- The pipeline constructs `CPEGEPAOptimizer` in the same two-phase way as
  `run_live.py`: create the optimizer first, then assign the traced student
  built against `optimizer.collector` and `optimizer.conntrail_config`.
- The pipeline defaults `ConntrailConfig` to `async_mode=False`,
  `entropy_alert_threshold=0.0`, `sample_rate=1.0` (preserving any base
  config's contrast model/model prices/cost settings) because synchronous
  trace collection before feedback is required.
- Before relying on mocks, verify this student shape against the installed
  dspy.GEPA's reflective-dataset path (a no-LLM probe or a fake reflection LM)
  so a dspy API change that breaks trace capture fails loudly in tests.

#### Feedback capture and evidence metrics

- `PromptAttemptRecord` gets optional `feedback: str | None = None`
  (serialization/backward compatible; existing constructors unaffected).
  `CPEFeedbackFunction` writes the generated feedback string onto the attempt
  record before invoking `on_attempt_scored`, so suggestion runs retain the
  exact CPE/cost/correctness advice given to GEPA.
- Suggestion evidence aggregates attempt records by exact candidate prompt
  text (same grouping idea as the dashboard): per candidate count, mean raw
  task score, mean entropy, fragile/boundary/confident counts, dominant
  attribution, total/mean tokens, estimated cost and latency. "Best
  candidate" in suggestion metrics and rationale always means the exact
  GEPA-selected optimized prompt that becomes `suggested_prompt`, not the
  dashboard's independent highest-mean/cheaper-on-ties candidate. The seed
  metrics are the attempts whose prompt text equals `baseline_prompt`. If the
  selected prompt has no attempt records, its metrics are `null` and the
  rationale says so; never substitute another candidate's metrics or
  feedback.
- Holdout evidence is computed outside GEPA by running seed and candidate with
  the adapter on every holdout example. Evaluation uses a no-trace config
  (`sample_rate=0.0`, `capture_cost=False`, `async_mode=True`) so holdout
  scoring does not add contrast-analysis calls or pollute attempt traces.
- Rationale is deterministic and evidence-based: holdout accuracy delta and
  p-value, constraint/gate results, seed vs candidate CPE/stability and cost
  deltas, plus an excerpt of recorded feedback for the selected candidate
  prompt (when present). No invented reflection transcript or unrecorded
  causal claims.

#### Gate and statistics

`paired_permutation_test(baseline_scores, candidate_scores, alpha=0.05,
seed=0) -> dict`:

- paired per-example differences `candidate_i - baseline_i`;
- one-sided paired sign-flip permutation test of the mean difference:
  exact enumeration over all `2^n` sign assignments for `n <= 14`; otherwise
  fixed-seed Monte Carlo (10,000 permutations) with `(count + 1) / (N + 1)`;
- returns `n`, `baseline_mean`, `candidate_mean`, `delta`, `p_value`, `alpha`,
  `passed` where passed means `delta > 0` and `p_value < alpha`.
- defaults `alpha=0.05`, `min_holdout=5` (with fewer than 5 paired examples the
  gate cannot pass at alpha 0.05; the rejection reason states this). Both are
  configurable.

Gate decision for the suggestion:

- `no_change`: optimized candidate text equals baseline (GEPA kept the seed
  or made no accepted edit that reached the result).
- `rejected`: candidate differs but any of: non-empty constraint violations,
  `delta <= 0`, `p_value >= alpha`, or `n < min_holdout`. Include every reason
  in the artifact; still include the candidate/diff/metrics for inspection.
- `recommended`: candidate differs, constraints pass, and the paired
  permutation gate passes.

#### `PromptSuggestion` and pipeline

```python
@dataclass
class PromptSuggestion:
    suggestion_id: str
    run_id: str
    target_name: str
    baseline_prompt: str
    suggested_prompt: str
    diff: str                         # unified diff: baseline -> candidate
    status: Literal["recommended", "rejected", "no_change"]
    rationale: str
    metrics: dict[str, Any]           # seed/best attempt aggregates
    constraints: dict[str, Any]       # violations + checked settings
    holdout: dict[str, Any]           # n, means, delta, p_value, alpha, min_holdout
    gate: dict[str, Any]              # passed, reasons
    created_at: str
    def to_dict(self) -> dict[str, Any]: ...
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PromptSuggestion": ...
```

Diff is produced with `difflib.unified_diff` using stable labels
`current/<target_name>` and `suggested/<target_name>` (no timestamps).
`suggestion_id` and `run_id` are UUIDs unless `run_id` is passed in.

`PromptSuggestionPipeline` (or `suggest_prompt` convenience function):

1. Validate target, adapter, splits, and metrics.
2. Construct `CPEGEPAOptimizer` with the wrapper student, `trainset`, `valset`,
   `task_metric_fn` bridging dspy Example/Prediction to adapter.metric,
   `output_field=adapter.output_field`, `cost_weight`,
   `base_conntrail_config`, and `gepa_kwargs` (caller supplies reflection LM,
   budget, etc.; pipeline forces `num_threads=1` unless caller overrides? Keep
   the existing requirement to run sequentially and document it; default
   `num_threads=1` when absent).
3. Run `compile()`; read seed and optimized instructions; collect attempts
   from `optimizer.attempt_records`.
4. Check constraints, evaluate seed/candidate on holdout, run gate.
5. Build `PromptSuggestion` with diff/rationale/metrics; call optional
   `on_suggestion` callback if provided; return it.
6. Optional `post_suggestion(collector_url, api_key, suggestion)` helper (or
   CLI responsibility) to POST to `/v1/gepa-suggestions`; failure logs a
   warning like the existing attempt poster and does not lose local output.

The pipeline never writes to the target file and never returns a modified
agent object beyond what dspy.GEPA compiled for the run.

### 2. Persistence and collector API (`src/conntrail_server/`)

- New migration `0005_gepa_suggestions.sql` (never edit applied migrations):

```sql
CREATE TABLE gepa_suggestions (
    suggestion_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    target_name TEXT NOT NULL,
    baseline_prompt TEXT NOT NULL,
    suggested_prompt TEXT NOT NULL,
    diff TEXT NOT NULL,
    status TEXT NOT NULL,
    rationale TEXT NOT NULL,
    metrics TEXT NOT NULL,
    constraints TEXT NOT NULL,
    holdout TEXT NOT NULL,
    gate TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX idx_gepa_suggestions_run_id ON gepa_suggestions(run_id);
```

  JSON columns stored as JSON text like traces/attempts. Store methods:
  `insert_gepa_suggestion(record)` (upsert by `suggestion_id`, returns id),
  `list_gepa_suggestions(run_id)` (insertion order), and row decoding.
- Extend `src/conntrail_server/routes/gepa.py`:
  - `POST /v1/gepa-suggestions` (status 201) accepts the suggestion payload
    (suggestion_id, run_id, target_name, baseline_prompt, suggested_prompt,
    diff, status, rationale, metrics, constraints, holdout, gate, created_at),
    validates status enum and JSON objects, upserts, returns `suggestion_id`.
  - `GET /v1/gepa-suggestions?run_id=...` returns
    `{run_id, suggestions: [...]}`; 404 when no suggestions exist for that
    run_id (same convention as attempts). Auth remains the router-level
    `require_api_key` dependency.
- `src/conntrail_client` gets
  `async get_gepa_suggestions(run_id) -> dict | None` returning None on 404.
  The dashboard uses the same client.

### 3. Dashboard (`src/conntrail_dashboard/`)

- `before_after` route fetches attempts and suggestions for the run (via
  mocked-friendly collector client method); keep all existing seed/best,
  delta and candidate-table behavior unchanged.
- If a run has suggestions but no/empty attempts, still render the suggestion
  panel and show a short note that no attempt records were persisted; only
  show the existing "no recorded attempts" error when there are neither
  attempts nor suggestions. If both exist, render suggestion panel above the
  existing seed/best cards.
- Add a suggestion panel above the seed/best cards when a run has suggestions
  (render all suggestions for the run, newest/first as returned):
  - status badge (`recommended`, `rejected`, `no_change`), target name,
    `run_id`, created_at;
  - unified diff in a `<pre>` (escaped, monospace, wraps on mobile);
  - rationale, holdout evidence (means, delta, p-value, n, gate reasons), and
    constraint violations;
  - suggested-prompt metrics (entropy/stability/cost deltas when present),
    clearly tied to the suggested prompt.
- If no suggestion exists for a run, render exactly as today (no regression).
  Dashboard client test double gains `get_gepa_suggestions` (existing test
  doubles updated/compatible via a default returning None; keep the existing
  no-attempts behavior for runs that have no suggestion either).
- Keep dashboard templates visually consistent with existing before/after
  styles; no marketing-site changes.

### 4. CLI and example integration

- Add `conntrail suggest` subcommand in `src/conntrail/cli.py`:
  - `--harness module:callable` (same loader pattern as `fixtures`): the
    callable returns a suggestion request/task (target, adapter, trainset,
    valset, holdout, metric options, gepa kwargs/base config) after the user's
    module configures LMs; CLI lazily imports `conntrail.gepa` and dspy so base
    CLI stays dependency-light.
  - Options: `--out PATH` (JSON suggestion, default
    `conntrail-suggestion.json`), `--diff-out PATH` (default
    `conntrail-suggestion.diff`), `--collector-url`, `--collector-api-key`,
    `--run-id`, `--alpha`, `--min-holdout`, `--max-metric-calls` (maps into
    gepa kwargs), `--cost-weight`.
  - Writes the suggestion JSON and diff locally; if collector URL is set,
    POSTs attempts via the existing `/v1/gepa-attempts` poster
    (`on_attempt_scored`) and the suggestion via `/v1/gepa-suggestions`, using
    the same `run_id` so the dashboard has complete before/after evidence.
    Persistence failures warn without losing local output.
  - Exit codes: `0` when status is `recommended`, `1` when status is
    `rejected` or `no_change` (valid run, no deployable suggestion), `2` for
    invalid input/harness errors (mirrors Hermes' fail-closed convention).
- Add an example harness under `examples/gepa/` on top of the existing policy
  task/trainset (user's "existing agent codebase" simulated by a prompt text
  and adapter wrapping the existing policy decision). It should read a target
  prompt file/text, supply train/val/holdout splits, configure student and
  reflection LMs using existing `make_lm` conventions, and produce a
  suggestion/diff. Keep existing `run_live.py` working; no need to rewrite it.
- Document the workflow in README / docs/TESTING / AGENTS.md as needed,
  including: suggestions are recommendations only, labels/evidence are
  measured, and the holdout gate is required for a recommended suggestion.

## Constraints and guardrails

- Fail closed: missing/invalid splits, target, adapter, metrics, or a
  constraint violation never yield `recommended`.
- Strict split separation: holdout examples are never passed to
  `CPEGEPAOptimizer` (verify with tests); duplicate canonical inputs across
  splits raise before model calls.
- No auto-apply/write-back/source mutation; suggestion artifact is read-only
  output.
- No silent costs: `max_metric_calls` and reflection LM are caller-supplied as
  today; the example/CLI document call budgets.
- dspy remains an optional extra; importing `conntrail`/CLI doesn't require
  dspy until `suggest`/GEPA code runs.
- Do not break existing `/v1/gepa-attempts`, before/after dashboard tests, or
  `CPEGEPAOptimizer` call signatures.

## Testing plan

- `tests/unit/test_gepa_suggestions.py`:
  - constraint violations for empty/too-long/growth/protected pass/fail;
  - paired permutation exact p-values (e.g. n=5 all positive p=1/32; ties;
    negative delta; Monte Carlo deterministic fallback); small-holdout
    rejection;
  - unified diff headers/content and round-trip `to_dict`/`from_dict`;
  - split validation (overlap/leak, missing fields);
  - `AdapterPredict` trace recording (with a fake trace list / settings) and
    an installed-dspy no-LLM probe that its trace entry is visible to a
    predictor-signature lookup like `DspyAdapter.make_reflective_dataset`;
  - `PromptSuggestionPipeline` with mocked `dspy.GEPA` / fake student and
    fake adapter: `no_change` when seed retained; `recommended` on significant
    held-out improvement; `rejected` on constraint violation, negative delta,
    or insufficient significance; holdout never passed to optimizer; seed and
    candidate holdout evaluations use no-trace config; traces collected into
    attempts (with a fake traced adapter) and rationale includes evidence;
    metrics/rationale match the selected optimized prompt when another
    candidate has a higher attempt mean score.
- `tests/unit/test_gepa_feedback.py` / `test_gepa_bridge.py`: feedback field
  recorded, existing behavior unchanged.
- `tests/unit/server/test_gepa_route.py`, `test_store.py`: migration 0005,
  suggestion insert upsert/idempotency, list filter/order, POST/GET round trip
  + 404 + validation + auth.
- `tests/unit/dashboard/test_before_after.py`: renders suggestion panel for
  recommended/rejected/no_change, diff escaping, gate reasons, holdout stats;
  suggestion-only run (suggestions without attempts) shows panel with note;
  no suggestion preserves current page.
- `tests/unit/test_cli.py` / `tests/unit/test_gepa_suggestions.py`: CLI
  harness loading, output JSON/diff writing, collector POST mocked, exit codes
  0/1/2.
- Optional `@pytest.mark.integration` + `@pytest.mark.slow` live suggestion run
  using the existing GEPA live test env gates (skips without keys).

## What's decided vs left to the builder

Decided here: approach 1; reuse dspy.GEPA/`CPEGEPAOptimizer`; prompt target +
generic adapter; three-way split with mandatory holdout gate; constraint rules;
statuses; unified diff/rationale/evidence artifact; new `gepa_suggestions`
persistence + API + dashboard panel + `conntrail suggest` CLI + example;
no auto-apply and no marketing-site work.

Left to the builder: exact module/dataclass layout and helper names, precise
JSON column/model details, template markup/styling for the suggestion panel,
CLI option spelling where not constrained above, and the concrete example
adapter/dataset wiring.
