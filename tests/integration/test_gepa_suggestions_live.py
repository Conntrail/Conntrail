"""Opt-in live integration test for the GEPA suggestion pipeline."""
from __future__ import annotations

from pathlib import Path

import pytest

from conntrail.gepa import PromptSuggestionPipeline
from examples.gepa.suggest_policy import build_task
from tests.conftest import live_llm_available


@pytest.mark.integration
@pytest.mark.slow
class TestGEPASuggestionsLive:
    @pytest.fixture(autouse=True)
    def require_live_llm(self):
        if not live_llm_available():
            pytest.skip("No live LLM available (cloud key or local server)")

    def test_suggestion_runs_with_real_dspy(self):
        prompt_path = Path(__file__).resolve().parents[2] / "examples" / "gepa" / "policy_prompt.txt"
        before_prompt = prompt_path.read_bytes()
        task = build_task()
        task.gepa_kwargs = dict(task.gepa_kwargs or {})
        task.gepa_kwargs["max_metric_calls"] = 8
        suggestion = PromptSuggestionPipeline(
            target=task.target,
            adapter=task.adapter,
            trainset=task.trainset,
            valset=task.valset,
            holdout=task.holdout,
            gepa_kwargs=task.gepa_kwargs,
            base_conntrail_config=task.base_conntrail_config,
            cost_weight=task.cost_weight,
            alpha=task.alpha,
            min_holdout=task.min_holdout,
        ).run()

        assert suggestion.status in {"recommended", "rejected", "no_change"}
        assert suggestion.target_name == task.target.name
        assert suggestion.holdout["n"] == len(task.holdout)
        assert prompt_path.read_bytes() == before_prompt
        assert suggestion.schema_version == "1"
        assert set(suggestion.manifest) >= {
            "split_sizes",
            "split_sha256",
            "gate",
            "reflection_model",
        }
        if suggestion.status == "recommended":
            assert suggestion.gate["passed"] is True
            assert suggestion.holdout["passed"] is True
            assert not suggestion.constraints["violations"]
        else:
            assert suggestion.gate["passed"] is False
