"""Lightweight tests for the policy prompt-suggestion example harness."""
from __future__ import annotations

import pytest

pytest.importorskip("dspy")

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
