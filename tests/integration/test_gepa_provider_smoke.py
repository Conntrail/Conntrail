"""Opt-in live smoke test for configured GEPA provider transports."""
from __future__ import annotations

import os

import pytest

pytest.importorskip("dspy")


@pytest.mark.integration
def test_configured_provider_smoke():
    model = os.environ.get("CONNTRAIL_GEPA_SMOKE_MODEL")
    if not model:
        pytest.skip("set CONNTRAIL_GEPA_SMOKE_MODEL to run provider smoke")
    from examples.gepa.run_live import make_lm

    lm = make_lm(model, max_tokens=32)
    result = lm("Reply with only: OK")
    assert isinstance(result, list) and result and str(result[0]).strip()
