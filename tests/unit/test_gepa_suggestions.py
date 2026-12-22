"""Unit tests for GEPA prompt-suggestion primitives (constraints, gate, diff, schema)."""
from __future__ import annotations

import pytest

from conntrail.gepa.suggestions import (
    PromptConstraints,
    PromptSuggestion,
    PromptTarget,
    build_unified_diff,
    constraint_violations,
    paired_permutation_test,
    validate_example_splits,
)

# --- constraints -----------------------------------------------------------------


def test_constraints_allow_valid_candidate():
    constraints = PromptConstraints(max_chars=80, max_growth=1.0, protected=("must escalate",))
    candidate = "If the customer demands a manager, you must escalate immediately."
    assert constraint_violations(candidate, "A baseline prompt for support routing.", constraints) == []


def test_constraints_reject_empty_and_whitespace():
    constraints = PromptConstraints()
    assert any("empty" in v.lower() for v in constraint_violations("", "baseline", constraints))
    assert any("empty" in v.lower() for v in constraint_violations("   \n", "baseline", constraints))
    assert constraint_violations("", "baseline", PromptConstraints(allow_empty=True)) == []


def test_constraints_reject_max_chars_and_growth():
    baseline = "1234567890"
    max_chars = PromptConstraints(max_chars=10)
    violations = constraint_violations("12345678901", baseline, max_chars)
    assert any("max_chars" in v for v in violations)

    growth = PromptConstraints(max_growth=0.1)
    too_long = constraint_violations("123456789012", baseline, growth)
    assert any("max_growth" in v for v in too_long)
    assert constraint_violations("12345678901", baseline, growth) == []
    assert constraint_violations("1234567890", baseline, growth) == []


def test_constraints_reject_missing_protected_phrase():
    constraints = PromptConstraints(protected=("must escalate",))
    violations = constraint_violations("Say sorry.", "old prompt", constraints)
    assert any("must escalate" in v for v in violations)


def test_constraints_reject_identical_candidate_allowed():
    assert constraint_violations("same prompt", "same prompt", PromptConstraints()) == []


def test_target_and_constraints_validation():
    with pytest.raises(ValueError):
        PromptTarget(name="  ", instructions="x")
    with pytest.raises(ValueError):
        PromptConstraints(max_chars=-1)
    with pytest.raises(ValueError):
        PromptConstraints(max_growth=-0.1)


# --- split validation -------------------------------------------------------------


def _examples():
    return (
        [{"case": "a", "resolution": "refund"}, {"case": "b", "resolution": "escalate"}],
        [{"case": "c", "resolution": "refund"}],
        [{"case": "d", "resolution": "store_credit"}],
    )


def test_validate_example_splits_accepts_disjoint_sets():
    trainset, valset, holdout = _examples()
    validate_example_splits(
        trainset, valset, holdout, input_keys=("case",), output_field="resolution"
    )


def test_validate_example_splits_rejects_missing_input_or_output():
    trainset, valset, holdout = _examples()
    with pytest.raises(ValueError):
        validate_example_splits(
            [{"resolution": "refund"}], valset, holdout, input_keys=("case",), output_field="resolution"
        )
    with pytest.raises(ValueError):
        validate_example_splits(
            [{"case": "a"}], valset, holdout, input_keys=("case",), output_field="resolution"
        )


def test_validate_example_splits_rejects_overlap():
    trainset, valset, holdout = _examples()
    overlapping = [{"case": "b", "resolution": "refund"}]
    with pytest.raises(ValueError, match="train"):
        validate_example_splits(
            trainset, overlapping, holdout, input_keys=("case",), output_field="resolution"
        )
    overlapping_holdout = [{"case": "a", "resolution": "refund"}]
    with pytest.raises(ValueError):
        validate_example_splits(
            trainset, valset, overlapping_holdout, input_keys=("case",), output_field="resolution"
        )


def test_validate_example_splits_rejects_empty_split():
    trainset, valset, holdout = _examples()
    with pytest.raises(ValueError):
        validate_example_splits(
            [], valset, holdout, input_keys=("case",), output_field="resolution"
        )


# --- paired permutation gate ------------------------------------------------------


def test_paired_permutation_exact_clean_sweep():
    result = paired_permutation_test([0, 0, 0, 0, 0], [1, 1, 1, 1, 1])
    assert result["n"] == 5
    assert result["delta"] == pytest.approx(1.0)
    assert result["p_value"] == pytest.approx(1 / 32)
    assert result["passed"] is True


def test_paired_permutation_ties_are_not_significant():
    same = paired_permutation_test([0.5, 0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5, 0.5])
    assert same["delta"] == 0.0
    assert same["passed"] is False

    mixed = paired_permutation_test([0, 0, 0, 1, 1], [0, 1, 0, 1, 0])
    assert mixed["delta"] <= 0.0
    assert mixed["passed"] is False


def test_paired_permutation_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        paired_permutation_test([1, 2], [1])
    with pytest.raises(ValueError):
        paired_permutation_test([], [])


def test_paired_permutation_monte_carlo_is_deterministic():
    baseline = [0.0] * 20
    candidate = [1.0] * 20
    first = paired_permutation_test(baseline, candidate, seed=0)
    second = paired_permutation_test(baseline, candidate, seed=0)
    assert first["passed"] is True
    assert first["p_value"] == second["p_value"]


# --- unified diff -----------------------------------------------------------------


def test_unified_diff_has_expected_headers_and_change():
    diff = build_unified_diff("old line", "new line", "support.instructions")
    assert "--- current/support.instructions" in diff
    assert "+++ suggested/support.instructions" in diff
    assert "-old line" in diff
    assert "+new line" in diff
    assert build_unified_diff("same", "same", "support.instructions") == ""


# --- suggestion artifact ----------------------------------------------------------


def test_prompt_suggestion_round_trips_dict():
    suggestion = PromptSuggestion(
        suggestion_id="s-1",
        run_id="r-1",
        target_name="support.instructions",
        baseline_prompt="old",
        suggested_prompt="new",
        diff="-old\n+new",
        status="recommended",
        rationale="Holdout improved.",
        metrics={"seed": {"attempts": 1}, "candidate": {"attempts": 2}},
        constraints={"settings": {"max_chars": 100}, "violations": []},
        holdout={"n": 5, "delta": 0.5, "p_value": 0.03125},
        gate={"passed": True, "reasons": []},
        created_at="2026-12-22T00:00:00+00:00",
    )
    data = suggestion.to_dict()
    assert data["status"] == "recommended"
    assert PromptSuggestion.from_dict(data) == suggestion


def test_prompt_suggestion_rejects_invalid_status():
    with pytest.raises(ValueError):
        PromptSuggestion(
            suggestion_id="s-1",
            run_id="r-1",
            target_name="t",
            baseline_prompt="a",
            suggested_prompt="b",
            diff="",
            status="maybe",  # type: ignore[arg-type]
            rationale="",
            metrics={},
            constraints={},
            holdout={},
            gate={},
            created_at="now",
        )
