"""Scripted real-DSPy contract test for the gated suggestion pipeline."""
from __future__ import annotations

import pytest

dspy = pytest.importorskip("dspy")

from conntrail.gepa import PromptSuggestionPipeline, PromptTarget  # noqa: E402


class ScriptedAdapter:
    input_keys = ("case",)
    output_field = "resolution"

    def run(self, instructions, inputs, config):
        improved = "improved" in instructions
        return {"resolution": "refund" if improved else "no_action"}

    def metric(self, gold, output):
        return 1.0 if output.get("resolution") == gold.get("resolution") else 0.0


class ScriptedProposer:
    def __init__(self, prompt: str):
        self.prompt = prompt
        self.calls = 0

    def __call__(self, candidate, reflective_dataset, components_to_update):
        self.calls += 1
        return {name: self.prompt for name in components_to_update}


def test_real_dspy_scripted_proposal_reaches_recommended():
    baseline = "baseline prompt"
    proposer = ScriptedProposer("improved prompt")
    target = PromptTarget(name="contract.instructions", instructions=baseline)
    pipeline = PromptSuggestionPipeline(
        target=target,
        adapter=ScriptedAdapter(),
        trainset=[{"case": c, "resolution": "refund"} for c in ("a", "b", "c")],
        valset=[{"case": "v", "resolution": "refund"}],
        holdout=[{"case": f"h{i}", "resolution": "refund"} for i in range(5)],
        gepa_kwargs={
            "instruction_proposer": proposer,
            "max_metric_calls": 12,
            "num_threads": 1,
            "use_merge": False,
            "skip_perfect_score": False,
        },
    )
    suggestion = pipeline.run()

    assert proposer.calls >= 1
    assert target.instructions == baseline
    assert suggestion.status == "recommended"
    assert suggestion.holdout["delta"] == pytest.approx(1.0)
    assert suggestion.holdout["p_value"] == pytest.approx(1 / 32)
    assert suggestion.constraints["violations"] == []
    assert suggestion.schema_version == "1"
    assert suggestion.manifest["split_sizes"] == {
        "trainset": 3,
        "valset": 1,
        "holdout": 5,
    }
    assert len(suggestion.manifest["split_sha256"]["holdout"]) == 64
