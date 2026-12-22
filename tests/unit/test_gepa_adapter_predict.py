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
