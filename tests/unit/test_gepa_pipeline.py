"""Unit tests for the GEPA suggestion pipeline (dspy mocked throughout)."""
from __future__ import annotations

import sys
from datetime import UTC, datetime
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest

from conntrail.config import ConntrailConfig
from conntrail.contrast import ContrastSet
from conntrail.gepa import PromptConstraints, PromptTarget
from conntrail.gepa.pipeline import PromptSuggestionPipeline, SuggestionTask, suggest_prompt
from conntrail.record import TraceRecord

# --- fake dspy module -------------------------------------------------------------


class _FakePrediction:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

    def items(self):
        return self.__dict__.items()

    def __getitem__(self, key):
        return getattr(self, key)


class _FakeSignature:
    def __init__(self, spec: str, instructions: str = ""):
        self.spec = spec
        self.instructions = instructions

    def with_instructions(self, instructions: str):
        return _FakeSignature(self.spec, instructions)

    def equals(self, other) -> bool:
        return isinstance(other, _FakeSignature) and (
            self.spec,
            self.instructions,
        ) == (other.spec, other.instructions)


class _FakePredict:
    def __init__(self, signature):
        self.signature = signature

    def __call__(self, **kwargs):
        return self.forward(**kwargs)

    def forward(self, **kwargs):  # pragma: no cover - overridden by AdapterPredict
        raise NotImplementedError


class _FakeModule:
    def __init__(self):
        pass

    def __call__(self, **kwargs):
        return self.forward(**kwargs)


class _FakeExample:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)
        self._inputs: tuple[str, ...] = ()

    def with_inputs(self, *keys: str):
        self._inputs = tuple(keys)
        return self

    def toDict(self):
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}

    def inputs(self):
        return {k: getattr(self, k) for k in self._inputs}


class _FakeGEPA:
    last = None
    behavior = None

    def __init__(self, metric=None, **kwargs):
        self.metric = metric
        self.kwargs = kwargs
        self.calls = []
        _FakeGEPA.last = self

    def compile(self, student, *, trainset, valset=None):
        self.calls.append((student, trainset, valset))
        if _FakeGEPA.behavior is None:
            return student
        return _FakeGEPA.behavior(self, student, trainset, valset)


def _install_gepa(monkeypatch, fake_dspy, behavior):
    _FakeGEPA.behavior = behavior
    _FakeGEPA.last = None
    setattr(fake_dspy, "GEPA", _FakeGEPA)
    return _FakeGEPA


@pytest.fixture
def fake_dspy(monkeypatch):
    mod = ModuleType("dspy")
    mod.Prediction = _FakePrediction
    mod.Signature = _FakeSignature
    mod.Predict = _FakePredict
    mod.Module = _FakeModule
    mod.Example = _FakeExample
    mod.settings = SimpleNamespace(trace=None, max_trace_size=10_000)
    mod.GEPA = _FakeGEPA
    monkeypatch.setitem(sys.modules, "dspy", mod)
    return mod


# --- helpers ----------------------------------------------------------------------


def _make_trace(entropy: float = 0.5, stability: str = "boundary") -> TraceRecord:
    return TraceRecord(
        trace_id="t1",
        node_id="resolve_case",
        timestamp=datetime.now(UTC),
        original_input="hello",
        original_route="refund",
        entropy_score=entropy,
        stability=stability,
        attribution_dimension="urgency/sentiment",
        plain_language_summary="summary",
        raw_contrasts=ContrastSet(similar="s", neutral="n", opposite="o"),
        raw_outputs={},
        counterfactual_route=None,
    )


class FakeAdapter:
    input_keys = ("case",)
    output_field = "resolution"

    def __init__(self, *, trace: bool = False, output_by_instruction=None, raise_on=None):
        self.trace = trace
        self.output_by_instruction = output_by_instruction or {}
        self.raise_on = raise_on
        self.calls: list[tuple[str, dict]] = []
        self.configs: list[ConntrailConfig] = []

    def run(self, instructions, inputs, config):
        self.calls.append((instructions, dict(inputs)))
        self.configs.append(config)
        if self.raise_on is not None and self.raise_on(instructions, inputs):
            raise RuntimeError("adapter failed")
        if self.trace and config.on_alert is not None:
            config.on_alert(_make_trace())
        if instructions in self.output_by_instruction:
            return {"resolution": self.output_by_instruction[instructions]}
        if "improved" in instructions:
            return {"resolution": "refund"}
        return {"resolution": "no_action"}

    def metric(self, gold, output):
        return 1.0 if output.get("resolution") == gold.get("resolution") else 0.0


def _splits(holdout_n: int = 5):
    trainset = [
        {"case": "train-a", "resolution": "refund"},
        {"case": "train-b", "resolution": "refund"},
    ]
    valset = [{"case": "val-a", "resolution": "refund"}]
    holdout = [
        {"case": f"hold-{i}", "resolution": "refund"} for i in range(holdout_n)
    ]
    return trainset, valset, holdout


def _rollout(gepa, student, examples):
    for ex in examples:
        inputs = {k: getattr(ex, k) for k in ex._inputs}
        pred = student(**inputs)
        gepa.metric(ex, pred)


def _target(constraints: PromptConstraints | None = None) -> PromptTarget:
    return PromptTarget(
        name="policy.instructions",
        instructions="baseline prompt",
        constraints=constraints or PromptConstraints(),
    )


# --- pipeline tests ---------------------------------------------------------------


def test_pipeline_returns_recommended_from_significant_holdout(fake_dspy):
    def behavior(gepa, student, trainset, valset):
        _rollout(gepa, student, trainset)
        student.predictor.signature = student.predictor.signature.with_instructions(
            "improved prompt"
        )
        _rollout(gepa, student, trainset)
        return student

    _install_gepa(fake_dspy, fake_dspy, behavior)
    trainset, valset, holdout = _splits()
    adapter = FakeAdapter()
    received = []
    suggestion = PromptSuggestionPipeline(
        target=_target(),
        adapter=adapter,
        trainset=trainset,
        valset=valset,
        holdout=holdout,
        on_suggestion=received.append,
    ).run()

    assert suggestion.status == "recommended"
    assert "+improved prompt" in suggestion.diff
    assert suggestion.holdout["p_value"] <= 1 / 32 + 1e-9
    assert suggestion.gate["passed"] is True
    assert suggestion.constraints["violations"] == []
    assert received == [suggestion]


def test_pipeline_returns_no_change_when_gepa_keeps_seed(fake_dspy):
    def behavior(gepa, student, trainset, valset):
        _rollout(gepa, student, trainset)
        return student

    _install_gepa(fake_dspy, fake_dspy, behavior)
    trainset, valset, holdout = _splits()
    suggestion = PromptSuggestionPipeline(
        target=_target(),
        adapter=FakeAdapter(),
        trainset=trainset,
        valset=valset,
        holdout=holdout,
    ).run()

    assert suggestion.status == "no_change"
    assert suggestion.diff == ""
    assert suggestion.gate["passed"] is False


def test_pipeline_rejects_constraint_violation(fake_dspy):
    def behavior(gepa, student, trainset, valset):
        _rollout(gepa, student, trainset)
        student.predictor.signature = student.predictor.signature.with_instructions(
            "improved prompt"
        )
        _rollout(gepa, student, trainset)
        return student

    _install_gepa(fake_dspy, fake_dspy, behavior)
    trainset, valset, holdout = _splits()
    suggestion = PromptSuggestionPipeline(
        target=_target(PromptConstraints(protected=("must escalate",))),
        adapter=FakeAdapter(),
        trainset=trainset,
        valset=valset,
        holdout=holdout,
    ).run()

    assert suggestion.status == "rejected"
    assert any("constraint" in reason for reason in suggestion.gate["reasons"])
    assert suggestion.gate["passed"] is False
    assert suggestion.constraints["violations"]


def test_pipeline_rejects_no_significant_delta(fake_dspy):
    def behavior(gepa, student, trainset, valset):
        _rollout(gepa, student, trainset)
        student.predictor.signature = student.predictor.signature.with_instructions(
            "improved prompt"
        )
        _rollout(gepa, student, trainset)
        return student

    _install_gepa(fake_dspy, fake_dspy, behavior)
    trainset, valset, holdout = _splits()
    adapter = FakeAdapter(
        output_by_instruction={"baseline prompt": "refund", "improved prompt": "refund"}
    )
    suggestion = PromptSuggestionPipeline(
        target=_target(),
        adapter=adapter,
        trainset=trainset,
        valset=valset,
        holdout=holdout,
    ).run()

    assert suggestion.status == "rejected"
    assert suggestion.holdout["delta"] == 0.0


def test_pipeline_rejects_too_few_holdout_examples(fake_dspy):
    def behavior(gepa, student, trainset, valset):
        _rollout(gepa, student, trainset)
        student.predictor.signature = student.predictor.signature.with_instructions(
            "improved prompt"
        )
        _rollout(gepa, student, trainset)
        return student

    _install_gepa(fake_dspy, fake_dspy, behavior)
    trainset, valset, holdout = _splits(holdout_n=4)
    suggestion = PromptSuggestionPipeline(
        target=_target(),
        adapter=FakeAdapter(),
        trainset=trainset,
        valset=valset,
        holdout=holdout,
    ).run()

    assert suggestion.status == "rejected"
    assert any("min_holdout" in reason for reason in suggestion.gate["reasons"])


def test_pipeline_never_passes_holdout_to_optimizer(fake_dspy):
    def behavior(gepa, student, trainset, valset):
        return student

    nach = _install_gepa(fake_dspy, fake_dspy, behavior)
    trainset, valset, holdout = _splits()
    PromptSuggestionPipeline(
        target=_target(),
        adapter=FakeAdapter(),
        trainset=trainset,
        valset=valset,
        holdout=holdout,
    ).run()

    assert nach.last is not None
    _, passed_train, passed_val = nach.last.calls[0]
    assert [ex.case for ex in passed_train] == ["train-a", "train-b"]
    assert [ex.case for ex in passed_val] == ["val-a"]
    assert all(ex.case != "hold-0" for ex in passed_train + passed_val)


def test_pipeline_holdout_uses_no_trace_config(fake_dspy):
    def behavior(gepa, student, trainset, valset):
        return student

    _install_gepa(fake_dspy, fake_dspy, behavior)
    trainset, valset, holdout = _splits()
    adapter = FakeAdapter()
    PromptSuggestionPipeline(
        target=_target(),
        adapter=adapter,
        trainset=trainset,
        valset=valset,
        holdout=holdout,
    ).run()

    assert len(adapter.configs) == 2 * len(holdout)
    for config in adapter.configs:
        assert config.sample_rate == 0.0
        assert config.capture_cost is False
        assert config.async_mode is True
        assert config.on_alert is None
        assert config.exporter is None


def test_pipeline_adapter_receives_only_input_fields(fake_dspy):
    def behavior(gepa, student, trainset, valset):
        return student

    _install_gepa(fake_dspy, fake_dspy, behavior)
    trainset, valset, holdout = _splits()
    adapter = FakeAdapter()
    PromptSuggestionPipeline(
        target=_target(),
        adapter=adapter,
        trainset=trainset,
        valset=valset,
        holdout=holdout,
    ).run()

    assert adapter.calls
    for _, inputs in adapter.calls:
        assert set(inputs) == {"case"}
        assert "resolution" not in inputs


def test_pipeline_works_without_traces_and_rationale_notes_none(fake_dspy):
    def behavior(gepa, student, trainset, valset):
        _rollout(gepa, student, trainset)
        student.predictor.signature = student.predictor.signature.with_instructions(
            "improved prompt"
        )
        _rollout(gepa, student, trainset)
        return student

    _install_gepa(fake_dspy, fake_dspy, behavior)
    trainset, valset, holdout = _splits()
    suggestion = PromptSuggestionPipeline(
        target=_target(),
        adapter=FakeAdapter(trace=False),
        trainset=trainset,
        valset=valset,
        holdout=holdout,
    ).run()

    assert suggestion.status == "recommended"
    assert "no conntrail traces" in suggestion.rationale.lower()


def test_pipeline_holdout_adapter_exception_counts_zero(fake_dspy):
    def behavior(gepa, student, trainset, valset):
        student.predictor.signature = student.predictor.signature.with_instructions(
            "improved prompt"
        )
        return student

    _install_gepa(fake_dspy, fake_dspy, behavior)
    trainset, valset, holdout = _splits()
    adapter = FakeAdapter(
        raise_on=lambda instructions, inputs: (
            instructions == "improved prompt" and inputs["case"] == "hold-2"
        )
    )
    suggestion = PromptSuggestionPipeline(
        target=_target(),
        adapter=adapter,
        trainset=trainset,
        valset=valset,
        holdout=holdout,
    ).run()

    assert suggestion.status == "rejected"  # 4/5 candidate still misses p/clean sweep
    assert suggestion.holdout["candidate_errors"] == 1
    assert suggestion.holdout["baseline_errors"] == 0


def test_pipeline_metrics_use_gepa_selected_prompt(fake_dspy):
    def behavior(gepa, student, trainset, valset):
        student.predictor.signature = student.predictor.signature.with_instructions(
            "other prompt"
        )
        _rollout(gepa, student, trainset)
        student.predictor.signature = student.predictor.signature.with_instructions(
            "improved prompt"
        )
        _rollout(gepa, student, trainset[:1])
        student.predictor.signature = student.predictor.signature.with_instructions(
            "selected without attempts"
        )
        return student

    _install_gepa(fake_dspy, fake_dspy, behavior)
    trainset, valset, holdout = _splits()
    adapter = FakeAdapter(
        output_by_instruction={
            "baseline prompt": "no_action",
            "other prompt": "refund",
            "improved prompt": "no_action",
            "selected without attempts": "refund",
        }
    )
    suggestion = PromptSuggestionPipeline(
        target=_target(),
        adapter=adapter,
        trainset=trainset,
        valset=valset,
        holdout=holdout,
    ).run()

    assert suggestion.suggested_prompt == "selected without attempts"
    assert suggestion.metrics["candidate"]["attempts"] == 0
    assert suggestion.metrics["candidate"]["mean_task_score"] is None
    assert suggestion.metrics["candidate"]["mean_entropy"] is None


def test_pipeline_rationale_contains_evidence(fake_dspy):
    def behavior(gepa, student, trainset, valset):
        _rollout(gepa, student, trainset)
        student.predictor.signature = student.predictor.signature.with_instructions(
            "improved prompt"
        )
        _rollout(gepa, student, trainset)
        return student

    _install_gepa(fake_dspy, fake_dspy, behavior)
    trainset, valset, holdout = _splits()
    suggestion = PromptSuggestionPipeline(
        target=_target(),
        adapter=FakeAdapter(trace=True),
        trainset=trainset,
        valset=valset,
        holdout=holdout,
    ).run()

    rationale = suggestion.rationale
    assert "Holdout" in rationale
    assert "p=" in rationale
    assert "entropy" in rationale.lower()
    assert "fragile" in rationale.lower()
    assert "GEPA feedback excerpt" in rationale


def test_suggestion_pipeline_validates_splits_before_optimizer_construction(
    fake_dspy, monkeypatch
):
    called = []
    monkeypatch.setattr(fake_dspy, "GEPA", MagicMock(side_effect=lambda **kw: called.append(kw)))
    trainset, valset, holdout = _splits()
    overlapping = [{"case": "train-a", "resolution": "refund"}]
    with pytest.raises(ValueError):
        PromptSuggestionPipeline(
            target=_target(),
            adapter=FakeAdapter(),
            trainset=trainset,
            valset=valset,
            holdout=overlapping,
        )
    assert called == []


def test_suggestion_task_and_convenience_wrapper(fake_dspy):
    def behavior(gepa, student, trainset, valset):
        return student

    _install_gepa(fake_dspy, fake_dspy, behavior)
    trainset, valset, holdout = _splits()
    task = SuggestionTask(
        target=_target(),
        adapter=FakeAdapter(),
        trainset=trainset,
        valset=valset,
        holdout=holdout,
    )
    suggestion = suggest_prompt(
        target=task.target,
        adapter=task.adapter,
        trainset=task.trainset,
        valset=task.valset,
        holdout=task.holdout,
    )
    assert suggestion.status == "no_change"

def test_pipeline_cost_weight_uses_adapter_last_usage(fake_dspy):
    class CostAwareAdapter(FakeAdapter):
        def run(self, instructions, inputs, config):
            improved = "improved" in instructions
            self.last_usage = (
                {
                    "input_tokens": 200,
                    "output_tokens": 20,
                    "cached_input_tokens": 0,
                    "cost_usd": 0.002,
                    "latency_ms": 10.0,
                }
                if improved
                else {
                    "input_tokens": 100,
                    "output_tokens": 10,
                    "cached_input_tokens": 0,
                    "cost_usd": 0.001,
                    "latency_ms": 8.0,
                }
            )
            return super().run(instructions, inputs, config)

        def metric(self, gold, output):
            return 0.9 if output.get("resolution") == "refund" else 0.0

    scores = []

    def behavior(gepa, student, trainset, valset):
        for phase, prompt in (("baseline", "baseline prompt"), ("candidate", "improved prompt")):
            student.predictor.signature = student.predictor.signature.with_instructions(prompt)
            for ex in trainset:
                inputs = {k: getattr(ex, k) for k in ex._inputs}
                pred = student(**inputs)
                result = gepa.metric(ex, pred)
                scores.append((phase, result.score, result.feedback))
        return student

    _install_gepa(fake_dspy, fake_dspy, behavior)
    trainset, valset, holdout = _splits()
    adapter = CostAwareAdapter(trace=True)
    suggestion = PromptSuggestionPipeline(
        target=_target(),
        adapter=adapter,
        trainset=trainset,
        valset=valset,
        holdout=holdout,
        cost_weight=0.2,
    ).run()

    by_phase = {}
    for phase, score, feedback in scores:
        by_phase.setdefault(phase, []).append((score, feedback))
    assert by_phase["baseline"][0][0] == pytest.approx(0.0)
    assert by_phase["candidate"][0][0] == pytest.approx(0.7)
    assert "200 in / 20 out tokens" in by_phase["candidate"][0][1]
    assert "Cost guidance" in by_phase["candidate"][0][1]
    assert suggestion.metrics["seed"]["total_input_tokens"] == 200
    assert suggestion.metrics["seed"]["total_output_tokens"] == 20
    assert suggestion.metrics["candidate"]["total_input_tokens"] == 400
    assert suggestion.metrics["candidate"]["total_output_tokens"] == 40
    assert suggestion.metrics["candidate"]["mean_cost_usd"] == pytest.approx(0.002)

def test_pipeline_populates_schema_version_and_manifest(fake_dspy):
    def behavior(gepa, student, trainset, valset):
        _rollout(gepa, student, trainset)
        student.predictor.signature = student.predictor.signature.with_instructions(
            "improved prompt"
        )
        _rollout(gepa, student, trainset)
        return student

    _install_gepa(fake_dspy, fake_dspy, behavior)
    trainset, valset, holdout = _splits()
    suggestion = PromptSuggestionPipeline(
        target=_target(),
        adapter=FakeAdapter(),
        trainset=trainset,
        valset=valset,
        holdout=holdout,
        gepa_kwargs={
            "max_metric_calls": 24,
            "reflection_lm": SimpleNamespace(model="openrouter/test"),
        },
    ).run()

    assert suggestion.schema_version == "1"
    assert suggestion.manifest["schema_version"] == "1"
    assert suggestion.manifest["target_name"] == "policy.instructions"
    assert suggestion.manifest["split_sizes"] == {
        "trainset": 2,
        "valset": 1,
        "holdout": 5,
    }
    assert suggestion.manifest["gate"] == {"alpha": 0.05, "min_holdout": 5}
    assert suggestion.manifest["budget"]["max_metric_calls"] == 24
    assert suggestion.manifest["reflection_model"] == "openrouter/test"


def test_pipeline_rejects_optimized_program_without_instructions(fake_dspy):
    def behavior(gepa, student, trainset, valset):
        return SimpleNamespace()

    _install_gepa(fake_dspy, fake_dspy, behavior)
    trainset, valset, holdout = _splits()
    received = []
    with pytest.raises(RuntimeError, match="without predictor instructions"):
        PromptSuggestionPipeline(
            target=_target(),
            adapter=FakeAdapter(),
            trainset=trainset,
            valset=valset,
            holdout=holdout,
            on_suggestion=received.append,
        ).run()
    assert received == []
