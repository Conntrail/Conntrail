"""Public API and lazy-import contract for the GEPA subsystem."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REQUIRED_EXPORTS = (
    "CPEGEPAOptimizer",
    "CPEFeedbackFunction",
    "PromptAdapter",
    "PromptConstraints",
    "PromptSuggestion",
    "PromptSuggestionPipeline",
    "PromptTarget",
    "SUGGESTION_SCHEMA_VERSION",
    "SuggestionTask",
    "TraceCollector",
    "PromptAttemptRecord",
    "build_run_manifest",
    "build_unified_diff",
    "constraint_violations",
    "cpe_feedback",
    "make_adapter_student",
    "paired_permutation_test",
    "suggest_prompt",
    "validate_example_splits",
)


def test_conntrail_gepa_exports_required_public_names():
    import conntrail.gepa as gepa

    for name in REQUIRED_EXPORTS:
        assert name in gepa.__all__, f"{name} missing from conntrail.gepa.__all__"
        assert getattr(gepa, name) is not None


def test_base_imports_work_with_dspy_unavailable():
    root = Path(__file__).resolve().parents[2]
    code = (
        "import sys; sys.modules['dspy'] = None; "
        "import conntrail; import conntrail.cli; import conntrail.gepa; "
        "print('ok')"
    )
    env = {**os.environ, "PYTHONPATH": str(root / "src")}
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout
