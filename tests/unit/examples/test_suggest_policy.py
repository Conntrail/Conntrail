"""Lightweight tests for the policy prompt-suggestion example harness."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest

pytest.importorskip("dspy")

import examples.gepa.suggest_policy as suggest_policy  # noqa: E402
from examples.gepa.policy_trainset import POLICY_TRAINSET  # noqa: E402
from examples.gepa.suggest_policy import (  # noqa: E402
    PolicyPromptAdapter,
    split_examples,
)


def test_split_examples_is_deterministic_disjoint_and_sized():
    first = split_examples(POLICY_TRAINSET)
    second = split_examples(POLICY_TRAINSET)
    assert first == second
    trainset, valset, holdout = first
    assert trainset and valset and len(holdout) >= 5
    case_sets = [{row["case"] for row in split} for split in (trainset, valset, holdout)]
    assert case_sets[0].isdisjoint(case_sets[1])
    assert case_sets[0].isdisjoint(case_sets[2])
    assert case_sets[1].isdisjoint(case_sets[2])
    assert all("resolution" in row for split in first for row in split)


def test_adapter_metric_exact_match_with_normalization():
    adapter = PolicyPromptAdapter(lm=None)
    assert adapter.metric(
        {"resolution": "refund"}, {"resolution": "refund"}
    ) == 1.0
    assert adapter.metric(
        {"resolution": "store_credit"}, {"resolution": "  Store Credit "}
    ) == 1.0
    assert adapter.metric(
        {"resolution": "refund"}, {"resolution": "escalate"}
    ) == 0.0
    assert adapter.metric({"resolution": "refund"}, {}) == 0.0


def test_policy_adapter_records_last_usage(monkeypatch):
    from conntrail import ConntrailConfig

    class FakeTracker:
        def get_total_tokens(self):
            return {
                "openai/test-model": {
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "prompt_tokens_details": {"cached_tokens": 1},
                }
            }

    @contextmanager
    def fake_track_usage():
        yield FakeTracker()

    class FakePolicyRouter:
        def __init__(self, *, instructions):
            self.instructions = instructions

        def __call__(self, *, case):
            return SimpleNamespace(resolution="refund")

    monkeypatch.setattr(suggest_policy, "PolicyRouter", FakePolicyRouter)
    monkeypatch.setattr(suggest_policy.dspy, "context", lambda **kwargs: nullcontext())
    monkeypatch.setattr(suggest_policy, "track_usage", fake_track_usage, raising=False)

    adapter = PolicyPromptAdapter(lm=None, local_model=True)
    assert adapter.last_usage is None
    result = adapter.run(
        "prompt",
        {"case": "x"},
        ConntrailConfig(sample_rate=0.0, capture_cost=False),
    )
    assert result == {"resolution": "refund"}
    assert adapter.last_usage is not None
    assert adapter.last_usage["input_tokens"] == 10
    assert adapter.last_usage["output_tokens"] == 2
    assert adapter.last_usage["cached_input_tokens"] == 1
    assert adapter.last_usage["cost_usd"] == 0.0
    assert isinstance(adapter.last_usage["latency_ms"], float)
    assert adapter.last_usage["latency_ms"] >= 0.0
