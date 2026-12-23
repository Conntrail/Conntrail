"""Real-dspy probe for the traced adapter predictor."""
from __future__ import annotations

import pytest

from conntrail.config import ConntrailConfig
from conntrail.gepa.bridge import TraceCollector
from conntrail.gepa.pipeline import make_adapter_student

dspy = pytest.importorskip("dspy")


class FakeAdapter:
    input_keys = ("case",)
    output_field = "resolution"

    def __init__(self):
        self.seen: list[tuple[str, dict]] = []
        self.fail = False

    def run(self, instructions, inputs, config):
        self.seen.append((instructions, dict(inputs)))
        if self.fail:
            raise RuntimeError("boom")
        return {"resolution": "refund" if "improved" in instructions else "no_action"}

    def metric(self, gold, output):
        return 1.0 if output.get("resolution") == gold.get("resolution") else 0.0


def test_adapter_predict_records_trace_and_reads_mutated_instructions():
    adapter = FakeAdapter()
    collector = TraceCollector()
    config = collector.make_config(
        ConntrailConfig(
            sample_rate=1.0,
            async_mode=False,
            entropy_alert_threshold=0.0,
            capture_cost=False,
        )
    )
    student = make_adapter_student(adapter, collector, config, "baseline instructions")

    with dspy.context(trace=[]):
        prediction = student(case="my package is late")
        trace = dspy.settings.trace.copy()

    assert prediction.resolution == "no_action"
    assert len(trace) == 1
    predictor, inputs, pred = trace[0]
    assert predictor is student.predictor
    assert predictor.signature.equals(student.predictor.signature)
    assert inputs == {"case": "my package is late"}
    assert pred.resolution == "no_action"
    assert len(collector.all_attempts) == 1
    assert collector.all_attempts[0].prompt_candidate == "baseline instructions"

    student.predictor.signature = student.predictor.signature.with_instructions(
        "improved instructions"
    )
    with dspy.context(trace=[]):
        prediction = student(case="my package is late")
        trace = dspy.settings.trace.copy()

    assert prediction.resolution == "refund"
    assert adapter.seen[-1][0] == "improved instructions"
    assert trace[0][0].signature.instructions == "improved instructions"
    assert len(collector.all_attempts) == 2


def test_adapter_predict_aborts_attempt_on_exception():
    adapter = FakeAdapter()
    collector = TraceCollector()
    config = collector.make_config(ConntrailConfig(sample_rate=1.0, async_mode=False))
    student = make_adapter_student(adapter, collector, config, "baseline instructions")

    adapter.fail = True
    with pytest.raises(RuntimeError, match="boom"):
        student(case="fails")

    assert collector.all_attempts == []
    with pytest.raises(RuntimeError, match="end_attempt"):
        collector.end_attempt()

    adapter.fail = False
    student(case="works")
    assert len(collector.all_attempts) == 1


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
        ConntrailConfig(
            sample_rate=1.0,
            async_mode=False,
            entropy_alert_threshold=0.0,
            capture_cost=False,
        )
    )
    student = make_adapter_student(adapter, collector, config, "baseline")
    student(case="hello")
    attempt = collector.all_attempts[0]
    assert attempt.token_usage == {
        "input_tokens": 120,
        "output_tokens": 15,
        "cached_input_tokens": 40,
    }
    assert attempt.cost_usd == 0.0012
    assert attempt.latency_ms == 42.0


def test_adapter_predict_ignores_malformed_last_usage():
    adapter = FakeAdapter()
    adapter.last_usage = {
        "input_tokens": True,
        "output_tokens": "bad",
        "cost_usd": float("nan"),
    }
    collector = TraceCollector()
    config = collector.make_config(ConntrailConfig(sample_rate=1.0, async_mode=False))
    student = make_adapter_student(adapter, collector, config, "baseline")
    student(case="hello")
    attempt = collector.all_attempts[0]
    assert attempt.token_usage is None
    assert attempt.cost_usd is None
    assert attempt.latency_ms is None


def test_adapter_predict_stamps_cost_only_usage():
    adapter = FakeAdapter()
    adapter.last_usage = {"cost_usd": 0.5, "latency_ms": 12.0}
    collector = TraceCollector()
    config = collector.make_config(ConntrailConfig(sample_rate=1.0, async_mode=False))
    student = make_adapter_student(adapter, collector, config, "baseline")
    student(case="hello")
    attempt = collector.all_attempts[0]
    assert attempt.token_usage is None
    assert attempt.cost_usd == 0.5
    assert attempt.latency_ms == 12.0


def test_trace_entry_builds_real_dspy_reflective_dataset():
    from types import SimpleNamespace

    from dspy.teleprompt.gepa.gepa_utils import DspyAdapter

    adapter = FakeAdapter()
    collector = TraceCollector()
    config = collector.make_config(ConntrailConfig(sample_rate=1.0, async_mode=False))
    student = make_adapter_student(adapter, collector, config, "baseline instructions")
    student.predictor.signature = student.predictor.signature.with_instructions(
        "improved instructions"
    )

    with dspy.context(trace=[]):
        prediction = student(case="my package is late")
        trace = dspy.settings.trace.copy()

    example = dspy.Example(case="my package is late", resolution="refund").with_inputs("case")

    def feedback_fn(
        predictor_output, predictor_inputs, module_inputs, module_outputs, captured_trace
    ):
        return {"score": 1.0, "feedback": "adapter feedback"}

    dspy_adapter = DspyAdapter(
        student_module=student,
        metric_fn=lambda gold, pred, trace=None: 1.0,
        feedback_map={"predictor": feedback_fn},
        num_threads=1,
    )
    batch = SimpleNamespace(
        trajectories=[
            {
                "trace": trace,
                "example": example,
                "prediction": prediction,
                "score": 1.0,
            }
        ]
    )
    reflective = dspy_adapter.make_reflective_dataset(
        {"predictor": "improved instructions"}, batch, ["predictor"]
    )
    assert reflective["predictor"][0]["Inputs"] == {"case": "my package is late"}
    assert reflective["predictor"][0]["Generated Outputs"] == {"resolution": "refund"}
    assert reflective["predictor"][0]["Feedback"] == "adapter feedback"


class _TracedProbeAdapter:
    input_keys = ("case",)
    output_field = "resolution"

    def run(self, instructions, inputs, config):
        from datetime import UTC, datetime

        from conntrail.contrast import ContrastSet
        from conntrail.record import TraceRecord

        case = inputs["case"]
        improved = "improved" in instructions
        if config.on_alert is not None:
            entropy = {"a": 0.1, "b": 0.8, "c": 0.3}.get(case, 0.2)
            stability = "fragile" if entropy > 0.6 else "confident"
            config.on_alert(
                TraceRecord(
                    trace_id=f"t-{case}",
                    node_id="resolve_case",
                    timestamp=datetime.now(UTC),
                    original_input=case,
                    original_route="refund",
                    entropy_score=entropy,
                    stability=stability,
                    attribution_dimension=f"dim-{case}",
                    plain_language_summary="summary",
                    raw_contrasts=ContrastSet(similar="s", neutral="n", opposite="o"),
                    raw_outputs={},
                    counterfactual_route=None,
                )
            )
        if case == "a":
            return {"resolution": "refund"}
        if case == "b":
            return {"resolution": "refund" if improved else "no_action"}
        return {"resolution": "no_action"}

    def metric(self, gold, output):
        return 1.0 if output.get("resolution") == gold.get("resolution") else 0.0


def test_real_gepa_compile_keeps_attempt_scores_feedback_and_hooks_consistent():
    from conntrail.gepa import PromptSuggestionPipeline, PromptTarget

    reflective_datasets = []

    class Proposer:
        def __call__(self, candidate, reflective_dataset, components_to_update):
            reflective_datasets.append(reflective_dataset)
            return {name: "improved prompt" for name in components_to_update}

    hook_records = []

    def hook(attempt):
        hook_records.append((attempt.attempt_id, attempt.scalar_score))

    adapter = _TracedProbeAdapter()
    pipeline = PromptSuggestionPipeline(
        target=PromptTarget(name="probe", instructions="baseline prompt"),
        adapter=adapter,
        trainset=[{"case": c, "resolution": "refund"} for c in ("a", "b", "c")],
        valset=[{"case": "v1", "resolution": "refund"}],
        holdout=[{"case": f"h{i}", "resolution": "refund"} for i in range(5)],
        gepa_kwargs={
            "instruction_proposer": Proposer(),
            "max_metric_calls": 12,
            "num_threads": 1,
            "use_merge": False,
            "skip_perfect_score": False,
        },
        on_attempt_scored=hook,
    )
    suggestion = pipeline.run()
    attempts = pipeline.optimizer.collector.all_attempts

    assert reflective_datasets, "expected GEPA to call the instruction proposer"
    reflective_records = reflective_datasets[0]["predictor"]
    by_case = {record["Inputs"]["case"]: record for record in reflective_records}
    assert by_case["a"]["Feedback"].count("Mean entropy: 0.100") == 1
    assert "dim-a" in by_case["a"]["Feedback"]
    assert "Mean entropy: 0.800" in by_case["b"]["Feedback"]
    assert "dim-b" in by_case["b"]["Feedback"]
    assert "Mean entropy: 0.300" in by_case["c"]["Feedback"]
    assert "dim-c" in by_case["c"]["Feedback"]

    hook_ids = [attempt_id for attempt_id, _ in hook_records]
    assert len(hook_ids) == len(set(hook_ids)) == len(attempts)
    hook_scores = dict(hook_records)
    for attempt in attempts:
        assert attempt.scalar_score == hook_scores[attempt.attempt_id]
        if attempt.traces:
            assert attempt.traces[0].attribution_dimension in attempt.feedback
    assert suggestion.metrics["seed"]["mean_task_score"] == pytest.approx(1 / 4)


def test_adapter_predict_ignores_overflowing_last_usage():
    adapter = FakeAdapter()
    adapter.last_usage = {
        "input_tokens": 10**400,
        "output_tokens": float("inf"),
        "cost_usd": -10**400,
    }
    collector = TraceCollector()
    config = collector.make_config(ConntrailConfig(sample_rate=1.0, async_mode=False))
    student = make_adapter_student(adapter, collector, config, "baseline")
    student(case="hello")
    attempt = collector.all_attempts[0]
    assert attempt.token_usage is None
    assert attempt.cost_usd is None
    assert attempt.latency_ms is None
