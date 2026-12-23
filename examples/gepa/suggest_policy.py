"""Example codebase adapter for GEPA prompt-improvement suggestions.

Run through the CLI from the repo root:

    PYTHONPATH=. conntrail suggest --harness examples.gepa.suggest_policy:build_task

The target is a weak prompt in ``examples/gepa/policy_prompt.txt``. The
adapter runs the existing ``PolicyRouter`` with candidate instructions inside
a traced ``NodeInterceptor`` so Conntrail captures contrast/entropy traces for
GEPA's feedback, and the suggestion pipeline evaluates the seed and proposed
prompts on a frozen holdout split. It never writes the prompt file.
"""
from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import dspy
from dspy.utils.usage_tracker import track_usage

from conntrail import ConntrailConfig
from conntrail.gepa import PromptConstraints, PromptTarget, SuggestionTask
from conntrail.interceptor import NodeInterceptor
from conntrail.utils.providers import DEFAULT_MODEL
from examples.gepa.policy_student import PolicyRouter
from examples.gepa.policy_trainset import POLICY_TRAINSET


def _example_dict(example: Any) -> dict[str, Any]:
    if isinstance(example, Mapping):
        return {"case": example["case"], "resolution": example["resolution"]}
    return {"case": example.case, "resolution": example.resolution}


def split_examples(
    examples: Sequence[Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic 50/25/25 split with a holdout of at least 5 examples."""
    items = [_example_dict(example) for example in examples]
    n = len(items)
    train_end = n // 2
    val_end = train_end + n // 4
    trainset = items[:train_end]
    valset = items[train_end:val_end]
    holdout = items[val_end:]
    if not trainset or not valset or len(holdout) < 5:
        raise ValueError(
            "need enough policy examples for non-empty train/val splits and >=5 holdout cases"
        )
    return trainset, valset, holdout


class PolicyPromptAdapter:
    """Runs the existing PolicyRouter decision with candidate instructions."""

    input_keys = ("case",)
    output_field = "resolution"

    def __init__(self, lm: Any, *, local_model: bool = False) -> None:
        self.lm = lm
        self.local_model = local_model
        self.last_usage: dict[str, Any] | None = None

    def run(self, instructions: str, inputs: dict[str, Any], config: ConntrailConfig) -> dict:
        self.last_usage = None
        async def decision(state: dict[str, Any]) -> dict[str, Any]:
            with dspy.context(lm=self.lm):
                prediction = PolicyRouter(instructions=instructions)(case=state["case"])
            return {"case": state["case"], "resolution": prediction.resolution}

        interceptor = NodeInterceptor(
            decision,
            node_id="resolve_case",
            config=config,
            input_key="case",
            route_key="resolution",
        )
        from examples.gepa.run_live import _dspy_usage_cost, _dspy_usage_summary

        started = time.perf_counter()
        with track_usage() as tracker:
            state = asyncio.run(interceptor({"case": inputs["case"]}))
        summary = _dspy_usage_summary(tracker)
        if summary is not None:
            self.last_usage = {
                "input_tokens": summary["input_tokens"],
                "output_tokens": summary["output_tokens"],
                "cached_input_tokens": summary["cached_input_tokens"],
                "cost_usd": 0.0 if self.local_model else _dspy_usage_cost(tracker),
                "latency_ms": (time.perf_counter() - started) * 1000,
            }
        return {"resolution": state["resolution"]}

    def metric(self, gold: dict[str, Any], output: dict[str, Any]) -> float:
        expected = str(gold.get("resolution", "")).strip().lower().replace(" ", "_")
        actual = str(output.get("resolution", "")).strip().lower().replace(" ", "_")
        return 1.0 if actual == expected else 0.0


def build_task() -> SuggestionTask:
    """CLI harness entry point: build the policy suggestion task."""
    from examples.gepa.run_live import (
        DEFAULT_REFLECTION_MODEL,
        DEFAULT_STUDENT_MODEL,
        make_lm,
    )

    student_model = os.environ.get("CONNTRAIL_GEPA_STUDENT_MODEL", DEFAULT_STUDENT_MODEL)
    reflection_model = os.environ.get(
        "CONNTRAIL_GEPA_REFLECTION_MODEL", DEFAULT_REFLECTION_MODEL
    )
    contrast_model = os.environ.get("CONNTRAIL_CONTRAST_MODEL", DEFAULT_MODEL)

    student_lm = make_lm(
        student_model, max_tokens=100 if student_model.startswith("local") else 600
    )
    reflection_lm = make_lm(
        reflection_model,
        max_tokens=1500 if reflection_model.startswith("local") else 4000,
    )
    dspy.settings.configure(lm=student_lm)

    prompt_path = Path(__file__).with_name("policy_prompt.txt")
    baseline = prompt_path.read_text(encoding="utf-8").strip()
    trainset, valset, holdout = split_examples(POLICY_TRAINSET)
    return SuggestionTask(
        target=PromptTarget(
            name="policy_resolver.instructions",
            instructions=baseline,
            constraints=PromptConstraints(max_chars=2000, max_growth=0.5),
        ),
        adapter=PolicyPromptAdapter(
            student_lm,
            local_model=student_model == "local" or student_model.startswith("local/"),
        ),
        trainset=trainset,
        valset=valset,
        holdout=holdout,
        gepa_kwargs={"reflection_lm": reflection_lm, "max_metric_calls": 12},
        base_conntrail_config=ConntrailConfig(
            contrast_model=contrast_model,
            sample_rate=1.0,
            entropy_alert_threshold=0.0,
            async_mode=False,
        ),
    )
