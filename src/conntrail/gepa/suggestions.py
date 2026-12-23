"""Prompt-improvement suggestion primitives: targets, constraints, gate math, artifact."""
from __future__ import annotations

import difflib
import hashlib
import itertools
import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from conntrail.config import ConntrailConfig

Status = Literal["recommended", "rejected", "no_change"]
_VALID_STATUSES = ("recommended", "rejected", "no_change")
SUGGESTION_SCHEMA_VERSION = "1"


@dataclass(frozen=True)
class PromptConstraints:
    """Guardrails a proposed prompt must satisfy before it can be recommended."""

    max_chars: int | None = None
    max_growth: float | None = None
    protected: tuple[str, ...] = ()
    allow_empty: bool = False

    def __post_init__(self) -> None:
        if self.max_chars is not None and self.max_chars < 0:
            raise ValueError(f"max_chars must be >= 0, got {self.max_chars}")
        if self.max_growth is not None and self.max_growth < 0:
            raise ValueError(f"max_growth must be >= 0, got {self.max_growth}")


@dataclass(frozen=True)
class PromptTarget:
    """The baseline prompt text to improve and the constraints on candidates."""

    name: str
    instructions: str
    constraints: PromptConstraints = field(default_factory=PromptConstraints)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("PromptTarget name must be non-empty")


class PromptAdapter:
    """Protocol for running an existing agent with candidate instructions.

    Implementations must declare the input fields passed to ``run``, the
    output field holding the decision, and the scalar metric used for one
    example. ``run`` receives the ``ConntrailConfig`` so an instrumented agent
    can pass it to ``NodeInterceptor``/``trace_node`` and have traces captured
    by the suggestion run.

    Adapters may optionally report rollout telemetry via ``last_usage`` after
    each ``run`` call. The recognized keys are ``input_tokens``,
    ``output_tokens``, ``cached_input_tokens``, ``cost_usd`` and
    ``latency_ms`` (all optional). Adapters should reset it to ``None`` at the
    start of ``run`` and set it only on success; the pipeline copies valid
    numeric values onto the attempt record.
    """

    input_keys: tuple[str, ...]
    output_field: str
    last_usage: dict[str, Any] | None = None

    def run(
        self, instructions: str, inputs: dict[str, Any], config: ConntrailConfig
    ) -> dict[str, Any]:  # pragma: no cover - protocol stub
        raise NotImplementedError

    def metric(self, gold: dict[str, Any], output: dict[str, Any]) -> float:
        return 1.0 if output.get(self.output_field) == gold.get(self.output_field) else 0.0


def constraint_violations(
    candidate: str, baseline: str, constraints: PromptConstraints
) -> list[str]:
    """Return human-readable constraint violations for a candidate prompt."""
    violations: list[str] = []
    if not constraints.allow_empty and not candidate.strip():
        violations.append("candidate prompt is empty")
    if constraints.max_chars is not None and len(candidate) > constraints.max_chars:
        violations.append(
            f"candidate length {len(candidate)} exceeds max_chars={constraints.max_chars}"
        )
    if constraints.max_growth is not None:
        max_len = len(baseline) * (1 + constraints.max_growth)
        if len(candidate) > max_len:
            violations.append(
                f"candidate length {len(candidate)} exceeds max_growth={constraints.max_growth} "
                f"of baseline length {len(baseline)} (max {max_len:g})"
            )
    for phrase in constraints.protected:
        if phrase not in candidate:
            violations.append(f"candidate is missing protected phrase {phrase!r}")
    return violations


def validate_example_splits(
    trainset: list[dict[str, Any]],
    valset: list[dict[str, Any]],
    holdout: list[dict[str, Any]],
    *,
    input_keys: tuple[str, ...],
    output_field: str,
) -> None:
    """Reject empty, malformed, or overlapping train/val/holdout splits."""
    seen: dict[str, str] = {}
    for split_name, split in (
        ("trainset", trainset),
        ("valset", valset),
        ("holdout", holdout),
    ):
        if not isinstance(split, list) or not split:
            raise ValueError(f"{split_name} must be a non-empty list")
        seen_in_split: set[str] = set()
        for example in split:
            if not isinstance(example, Mapping):
                raise ValueError(f"{split_name} examples must be mappings")
            for key in input_keys:
                if key not in example:
                    raise ValueError(f"{split_name} example is missing input key {key!r}")
            if output_field not in example:
                raise ValueError(
                    f"{split_name} example is missing output field {output_field!r}"
                )
            canonical = json.dumps(
                [example.get(key) for key in input_keys], sort_keys=True, default=str
            )
            if canonical in seen_in_split:
                raise ValueError(f"{split_name} contains duplicate input {canonical}")
            if canonical in seen:
                raise ValueError(
                    f"{split_name} overlaps {seen[canonical]} on input {canonical}"
                )
            seen_in_split.add(canonical)
            seen[canonical] = split_name


def paired_permutation_test(
    baseline_scores: Sequence[float],
    candidate_scores: Sequence[float],
    *,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    """One-sided paired sign-flip permutation test on mean candidate - baseline."""
    baseline = [float(x) for x in baseline_scores]
    candidate = [float(x) for x in candidate_scores]
    if not baseline or len(baseline) != len(candidate):
        raise ValueError("baseline and candidate scores must be non-empty and equal length")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    n = len(baseline)
    diffs = [c - b for b, c in zip(baseline, candidate)]
    baseline_mean = sum(baseline) / n
    candidate_mean = sum(candidate) / n
    delta = sum(diffs) / n

    if n <= 14:
        count = 0
        for signs in itertools.product((-1, 1), repeat=n):
            permuted = sum(d * s for d, s in zip(diffs, signs)) / n
            if permuted >= delta - 1e-12:
                count += 1
        p_value = count / (2**n)
    else:
        rng = random.Random(seed)
        trials = 10_000
        count = 0
        for _ in range(trials):
            permuted = sum(d * rng.choice((-1, 1)) for d in diffs) / n
            if permuted >= delta - 1e-12:
                count += 1
        p_value = (count + 1) / (trials + 1)

    return {
        "n": n,
        "baseline_mean": float(baseline_mean),
        "candidate_mean": float(candidate_mean),
        "delta": float(delta),
        "p_value": float(p_value),
        "alpha": float(alpha),
        "passed": bool(delta > 0.0 and p_value < alpha),
    }


def _split_digest(rows: list[dict[str, Any]]) -> str:
    """Stable SHA-256 over a split, preserving order but not dict key order."""
    canonical = json.dumps(rows, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_run_manifest(
    *,
    target_name: str,
    input_keys: tuple[str, ...],
    output_field: str,
    trainset: list[dict[str, Any]],
    valset: list[dict[str, Any]],
    holdout: list[dict[str, Any]],
    constraints: PromptConstraints,
    alpha: float,
    min_holdout: int,
    cost_weight: float,
    gepa_kwargs: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build a deterministic, secret-free provenance manifest for a suggestion run."""
    from conntrail import __version__

    kwargs = dict(gepa_kwargs or {})
    budget_keys = (
        "max_metric_calls",
        "max_full_evals",
        "auto",
        "num_threads",
        "reflection_minibatch_size",
        "use_merge",
        "skip_perfect_score",
    )
    return {
        "schema_version": SUGGESTION_SCHEMA_VERSION,
        "conntrail_version": __version__,
        "target_name": target_name,
        "input_keys": list(input_keys),
        "output_field": output_field,
        "split_sizes": {
            "trainset": len(trainset),
            "valset": len(valset),
            "holdout": len(holdout),
        },
        "split_sha256": {
            "trainset": _split_digest(trainset),
            "valset": _split_digest(valset),
            "holdout": _split_digest(holdout),
        },
        "constraints": {
            "max_chars": constraints.max_chars,
            "max_growth": constraints.max_growth,
            "protected": list(constraints.protected),
            "allow_empty": constraints.allow_empty,
        },
        "gate": {"alpha": alpha, "min_holdout": min_holdout},
        "cost_weight": cost_weight,
        "budget": {key: kwargs[key] for key in budget_keys if key in kwargs},
        "reflection_model": getattr(kwargs.get("reflection_lm"), "model", None),
    }


def build_unified_diff(baseline: str, candidate: str, target_name: str) -> str:
    """Stable unified diff from the baseline prompt to the candidate prompt."""
    lines = difflib.unified_diff(
        baseline.splitlines(),
        candidate.splitlines(),
        fromfile=f"current/{target_name}",
        tofile=f"suggested/{target_name}",
        lineterm="",
    )
    return "\n".join(lines)


@dataclass
class PromptSuggestion:
    """A reviewable, never-auto-applied prompt-improvement recommendation."""

    suggestion_id: str
    run_id: str
    target_name: str
    baseline_prompt: str
    suggested_prompt: str
    diff: str
    status: Status
    rationale: str
    metrics: dict[str, Any]
    constraints: dict[str, Any]
    holdout: dict[str, Any]
    gate: dict[str, Any]
    created_at: str
    schema_version: str = SUGGESTION_SCHEMA_VERSION
    manifest: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in _VALID_STATUSES:
            raise ValueError(
                f"status must be one of {_VALID_STATUSES}, got {self.status!r}"
            )
        if not isinstance(self.schema_version, str) or not self.schema_version.strip():
            raise ValueError("schema_version must be a non-empty string")
        if not isinstance(self.manifest, dict):
            raise ValueError("manifest must be a dict")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PromptSuggestion:
        return cls(**data)
