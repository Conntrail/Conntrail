"""Suggestion pipeline built on CPEGEPAOptimizer (dspy imported lazily)."""
from __future__ import annotations

import math
import uuid
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any

from conntrail.config import ConntrailConfig

from .bridge import TraceCollector
from .optimizer import CPEGEPAOptimizer
from .schema import PromptAttemptRecord
from .suggestions import (
    SUGGESTION_SCHEMA_VERSION,
    PromptAdapter,
    PromptSuggestion,
    PromptTarget,
    build_run_manifest,
    build_unified_diff,
    constraint_violations,
    paired_permutation_test,
    validate_example_splits,
)


@dataclass
class SuggestionTask:
    """Harness-friendly bundle of everything a suggestion run needs."""

    target: PromptTarget
    adapter: PromptAdapter
    trainset: list[dict[str, Any]]
    valset: list[dict[str, Any]]
    holdout: list[dict[str, Any]]
    gepa_kwargs: dict[str, Any] | None = None
    base_conntrail_config: ConntrailConfig | None = None
    cost_weight: float = 0.1
    alpha: float = 0.05
    min_holdout: int = 5


def _finite_number(value: Any) -> int | float | None:
    """Return a finite int/float (never bool) or None for invalid telemetry."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    return value if math.isfinite(number) else None


def _record_adapter_usage(attempt: PromptAttemptRecord, adapter: PromptAdapter) -> None:
    """Copy optional adapter.last_usage telemetry onto a completed attempt."""
    usage = getattr(adapter, "last_usage", None)
    if not isinstance(usage, Mapping):
        return
    usage = dict(usage)
    token_keys = ("input_tokens", "output_tokens", "cached_input_tokens")
    token_values: dict[str, int] = {}
    token_seen = False
    for key in token_keys:
        number = _finite_number(usage.get(key))
        if number is not None:
            token_seen = True
            token_values[key] = int(number)
    if token_seen:
        attempt.token_usage = {key: token_values.get(key, 0) for key in token_keys}
    cost = _finite_number(usage.get("cost_usd"))
    if cost is not None:
        attempt.cost_usd = float(cost)
    latency = _finite_number(usage.get("latency_ms"))
    if latency is not None:
        attempt.latency_ms = float(latency)


def make_adapter_student(
    adapter: PromptAdapter,
    collector: TraceCollector,
    config: ConntrailConfig,
    instructions: str,
) -> Any:
    """Build a dspy.Module whose mutable predictor runs ``adapter`` and records traces."""
    import dspy

    input_spec = ", ".join(adapter.input_keys)
    signature = dspy.Signature(f"{input_spec} -> {adapter.output_field}").with_instructions(
        instructions
    )

    class AdapterPredict(dspy.Predict):
        def forward(self, **kwargs):
            input_values = {key: kwargs[key] for key in adapter.input_keys if key in kwargs}
            current_instructions = self.signature.instructions
            collector.begin_attempt(current_instructions)
            try:
                output = adapter.run(current_instructions, input_values, config)
            except Exception:
                collector.abort_attempt()
                raise
            attempt = collector.end_attempt()
            _record_adapter_usage(attempt, adapter)
            prediction = dspy.Prediction(**output)
            prediction._conntrail_attempt_id = attempt.attempt_id
            trace = dspy.settings.trace
            limit = dspy.settings.max_trace_size
            if trace is not None and limit and limit > 0:
                if len(trace) >= limit:
                    trace.pop(0)
                trace.append((self, dict(input_values), prediction))
            return prediction

    class AdapterStudent(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.predictor = AdapterPredict(signature)

        def forward(self, **inputs):
            return self.predictor(**inputs)

    return AdapterStudent()


def _score_holdout(
    instructions: str,
    examples: list[dict[str, Any]],
    adapter: PromptAdapter,
    config: ConntrailConfig,
) -> tuple[list[float], int]:
    scores: list[float] = []
    errors = 0
    for example in examples:
        inputs = {key: example[key] for key in adapter.input_keys}
        try:
            output = adapter.run(instructions, inputs, config)
            score = float(adapter.metric(example, output))
        except Exception:
            errors += 1
            score = 0.0
        scores.append(score)
    return scores, errors


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _summarize_attempts(
    attempts: list[PromptAttemptRecord], prompt_text: str
) -> dict[str, Any]:
    matching = [attempt for attempt in attempts if attempt.prompt_candidate == prompt_text]
    traces = [trace for attempt in matching for trace in attempt.traces]
    n_traces = len(traces)
    fragile_count = sum(1 for trace in traces if trace.stability == "fragile")
    boundary_count = sum(1 for trace in traces if trace.stability == "boundary")
    confident_count = n_traces - fragile_count - boundary_count
    mean_entropy = (
        sum(trace.entropy_score for trace in traces) / n_traces if n_traces else None
    )
    dominant_attribution = (
        Counter(trace.attribution_dimension for trace in traces).most_common(1)[0][0]
        if traces
        else None
    )
    scores = [attempt.scalar_score for attempt in matching if attempt.scalar_score is not None]
    inputs = [
        attempt.total_input_tokens
        for attempt in matching
        if attempt.total_input_tokens is not None
    ]
    outputs = [
        attempt.total_output_tokens
        for attempt in matching
        if attempt.total_output_tokens is not None
    ]
    costs = [
        attempt.total_cost_usd
        for attempt in matching
        if attempt.total_cost_usd is not None
    ]
    latencies = [
        attempt.mean_latency_ms
        for attempt in matching
        if attempt.mean_latency_ms is not None
    ]
    return {
        "attempts": len(matching),
        "mean_task_score": _mean(scores),
        "mean_entropy": float(mean_entropy) if mean_entropy is not None else None,
        "fragile_count": fragile_count,
        "boundary_count": boundary_count,
        "confident_count": confident_count,
        "dominant_attribution": dominant_attribution,
        "total_input_tokens": sum(inputs) if inputs else None,
        "total_output_tokens": sum(outputs) if outputs else None,
        "mean_input_tokens": _mean([float(x) for x in inputs]),
        "mean_output_tokens": _mean([float(x) for x in outputs]),
        "mean_cost_usd": _mean([float(x) for x in costs]),
        "mean_latency_ms": _mean([float(x) for x in latencies]),
    }


def _summary_line(label: str, summary: dict[str, Any]) -> str:
    if summary["attempts"] == 0:
        return f"{label}: no recorded attempts for this prompt (metrics null)."
    parts: list[str] = []
    if summary["mean_task_score"] is not None:
        parts.append(f"mean task score {summary['mean_task_score']:.3f}")
    if summary["mean_entropy"] is not None:
        parts.append(
            f"mean entropy {summary['mean_entropy']:.3f}, fragile {summary['fragile_count']}, "
            f"boundary {summary['boundary_count']}, confident {summary['confident_count']}, "
            f"dominant attribution {summary['dominant_attribution'] or 'none'}"
        )
    if summary["mean_cost_usd"] is not None:
        parts.append(f"mean cost ${summary['mean_cost_usd']:.4f}")
    if not parts:
        parts.append("no scalar or trace telemetry recorded")
    return f"{label} attempts ({summary['attempts']}): " + "; ".join(parts)


def _feedback_excerpt(attempts: list[PromptAttemptRecord], candidate_prompt: str) -> str | None:
    for attempt in attempts:
        if attempt.prompt_candidate == candidate_prompt and attempt.feedback:
            collapsed = " ".join(attempt.feedback.split())
            return collapsed[:300]
    return None


def _build_rationale(
    *,
    status: str,
    gate_passed: bool,
    reasons: list[str],
    violations: list[str],
    holdout: dict[str, Any],
    alpha: float,
    seed: dict[str, Any],
    candidate: dict[str, Any],
    attempts: list[PromptAttemptRecord],
    candidate_prompt: str,
) -> str:
    lines = [
        f"Holdout: seed {holdout['baseline_mean']:.3f} -> candidate "
        f"{holdout['candidate_mean']:.3f} over n={holdout['n']} "
        f"(delta={holdout['delta']:+.3f}, p={holdout['p_value']:.4f}, alpha={alpha})."
    ]
    if status == "no_change":
        lines.append("GEPA kept the baseline instructions; no candidate edit was accepted.")
    elif gate_passed:
        lines.append(
            "Gate passed: candidate differs from baseline and meets constraints and the holdout gate."
        )
    else:
        lines.append("Gate failed: " + "; ".join(reasons or ["gate not passed"]) + ".")
    if violations and status != "no_change":
        lines.append("Constraint violations: " + "; ".join(violations) + ".")
    lines.append(_summary_line("Seed", seed))
    lines.append(_summary_line("Candidate", candidate))
    if seed["mean_entropy"] is None and candidate["mean_entropy"] is None:
        lines.append(
            "No Conntrail traces were available for these attempts; CPE stability advice is unavailable."
        )
    excerpt = _feedback_excerpt(attempts, candidate_prompt)
    if excerpt:
        lines.append(f"GEPA feedback excerpt: {excerpt}")
    return "\n".join(lines)


class PromptSuggestionPipeline:
    """Run GEPA on one prompt target and return a gated PromptSuggestion."""

    def __init__(
        self,
        *,
        target: PromptTarget,
        adapter: PromptAdapter,
        trainset: list[dict[str, Any]],
        valset: list[dict[str, Any]],
        holdout: list[dict[str, Any]],
        gepa_kwargs: dict[str, Any] | None = None,
        base_conntrail_config: ConntrailConfig | None = None,
        cost_weight: float = 0.1,
        alpha: float = 0.05,
        min_holdout: int = 5,
        run_id: str | None = None,
        on_attempt_scored: Callable[[PromptAttemptRecord], None] | None = None,
        on_suggestion: Callable[[PromptSuggestion], None] | None = None,
    ) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if min_holdout < 1:
            raise ValueError(f"min_holdout must be >= 1, got {min_holdout}")
        validate_example_splits(
            trainset,
            valset,
            holdout,
            input_keys=adapter.input_keys,
            output_field=adapter.output_field,
        )
        self.target = target
        self.adapter = adapter
        self.trainset = trainset
        self.valset = valset
        self.holdout = holdout
        self.gepa_kwargs = dict(gepa_kwargs) if gepa_kwargs else None
        self.base_conntrail_config = base_conntrail_config
        self.cost_weight = cost_weight
        self.alpha = alpha
        self.min_holdout = min_holdout
        self.run_id = run_id or str(uuid.uuid4())
        self.on_attempt_scored = on_attempt_scored
        self.on_suggestion = on_suggestion
        self.optimizer: CPEGEPAOptimizer | None = None

    def run(self) -> PromptSuggestion:
        import dspy

        base_config = self.base_conntrail_config or ConntrailConfig()
        config = replace(
            base_config,
            async_mode=False,
            entropy_alert_threshold=0.0,
            sample_rate=1.0,
        )
        dspy_trainset = [
            dspy.Example(**example).with_inputs(*self.adapter.input_keys)
            for example in self.trainset
        ]
        dspy_valset = [
            dspy.Example(**example).with_inputs(*self.adapter.input_keys)
            for example in self.valset
        ]

        def metric_bridge(gold, pred):
            return float(self.adapter.metric(gold.toDict(), dict(pred.items())))

        gepa_kwargs = dict(self.gepa_kwargs or {})
        gepa_kwargs.setdefault("num_threads", 1)
        manifest = build_run_manifest(
            target_name=self.target.name,
            input_keys=self.adapter.input_keys,
            output_field=self.adapter.output_field,
            trainset=self.trainset,
            valset=self.valset,
            holdout=self.holdout,
            constraints=self.target.constraints,
            alpha=self.alpha,
            min_holdout=self.min_holdout,
            cost_weight=self.cost_weight,
            gepa_kwargs=gepa_kwargs,
        )
        optimizer = CPEGEPAOptimizer(
            student=None,
            trainset=dspy_trainset,
            valset=dspy_valset,
            task_metric_fn=metric_bridge,
            base_conntrail_config=config,
            gepa_kwargs=gepa_kwargs,
            on_attempt_scored=self.on_attempt_scored,
            cost_weight=self.cost_weight,
            output_field=self.adapter.output_field,
        )
        student = make_adapter_student(
            self.adapter,
            optimizer.collector,
            optimizer.conntrail_config,
            self.target.instructions,
        )
        optimizer.student = student
        self.optimizer = optimizer
        optimized = optimizer.compile()
        signature = getattr(getattr(optimized, "predictor", None), "signature", None)
        candidate_prompt = getattr(signature, "instructions", None)
        if not isinstance(candidate_prompt, str) or not candidate_prompt.strip():
            raise RuntimeError(
                "GEPA returned an optimized program without predictor instructions"
            )
        baseline_prompt = self.target.instructions

        violations = constraint_violations(
            candidate_prompt, baseline_prompt, self.target.constraints
        )
        eval_config = replace(
            optimizer.conntrail_config,
            sample_rate=0.0,
            async_mode=True,
            capture_cost=False,
            on_alert=None,
            exporter=None,
        )
        baseline_scores, baseline_errors = _score_holdout(
            baseline_prompt, self.holdout, self.adapter, eval_config
        )
        candidate_scores, candidate_errors = _score_holdout(
            candidate_prompt, self.holdout, self.adapter, eval_config
        )
        holdout = paired_permutation_test(
            baseline_scores, candidate_scores, alpha=self.alpha
        )
        holdout.update(
            {
                "min_holdout": self.min_holdout,
                "baseline_errors": baseline_errors,
                "candidate_errors": candidate_errors,
            }
        )

        if candidate_prompt == baseline_prompt:
            status = "no_change"
            gate_passed = False
            reasons = ["candidate is unchanged from baseline"]
        else:
            reasons = []
            if violations:
                reasons.append("constraints failed: " + "; ".join(violations))
            if holdout["n"] < self.min_holdout:
                reasons.append(
                    f"min_holdout not met: {holdout['n']} < {self.min_holdout}"
                )
            if holdout["delta"] <= 0.0:
                reasons.append(f"no holdout improvement: delta={holdout['delta']:+.3f}")
            if holdout["p_value"] >= self.alpha:
                reasons.append(
                    f"not significant: p={holdout['p_value']:.4f} >= alpha={self.alpha}"
                )
            gate_passed = not reasons and bool(holdout["passed"])
            status = "recommended" if gate_passed else "rejected"

        attempts = optimizer.attempt_records
        seed_summary = _summarize_attempts(attempts, baseline_prompt)
        candidate_summary = _summarize_attempts(attempts, candidate_prompt)
        constraints = {
            "settings": {
                "max_chars": self.target.constraints.max_chars,
                "max_growth": self.target.constraints.max_growth,
                "protected": list(self.target.constraints.protected),
                "allow_empty": self.target.constraints.allow_empty,
            },
            "violations": violations,
        }
        rationale = _build_rationale(
            status=status,
            gate_passed=gate_passed,
            reasons=reasons,
            violations=violations,
            holdout=holdout,
            alpha=self.alpha,
            seed=seed_summary,
            candidate=candidate_summary,
            attempts=attempts,
            candidate_prompt=candidate_prompt,
        )
        suggestion = PromptSuggestion(
            suggestion_id=str(uuid.uuid4()),
            run_id=self.run_id,
            target_name=self.target.name,
            baseline_prompt=baseline_prompt,
            suggested_prompt=candidate_prompt,
            diff=build_unified_diff(baseline_prompt, candidate_prompt, self.target.name),
            status=status,
            rationale=rationale,
            metrics={"seed": seed_summary, "candidate": candidate_summary},
            constraints=constraints,
            holdout=holdout,
            gate={"passed": gate_passed, "reasons": reasons},
            created_at=datetime.now(UTC).isoformat(),
            schema_version=SUGGESTION_SCHEMA_VERSION,
            manifest=manifest,
        )
        if self.on_suggestion is not None:
            self.on_suggestion(suggestion)
        return suggestion


def suggest_prompt(**kwargs: Any) -> PromptSuggestion:
    return PromptSuggestionPipeline(**kwargs).run()
