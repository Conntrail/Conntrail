"""
Live integration tests for the demo service (bring-your-own-key).

These hit a real provider using the test visitor key in DEMO_TEST_API_KEY and
are skipped unless it is present. Optionally set DEMO_TEST_PROVIDER (default
openai) and DEMO_TEST_MODEL. Marked `integration` so the default unit run
skips them.
"""
from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

from demo.service.app import app
from demo.service.models import PROVIDERS
from demo.service.router import AgentBlueprint, RouteDef
from demo.service.runner import run_analysis

pytestmark = pytest.mark.integration

_API_KEY = os.getenv("DEMO_TEST_API_KEY")
_PROVIDER = os.getenv("DEMO_TEST_PROVIDER", "openai")
_MODEL = os.getenv("DEMO_TEST_MODEL", "")
_HAVE_KEY = bool(_API_KEY)
_skip = pytest.mark.skipif(not _HAVE_KEY, reason="needs DEMO_TEST_API_KEY")


def _support_blueprint() -> AgentBlueprint:
    return AgentBlueprint(
        name="Support router",
        role="the routing layer of a customer-support agent",
        routes=[
            RouteDef(id="refund", description="the customer wants money back for an order"),
            RouteDef(id="order_status", description="the customer asks about delivery status"),
            RouteDef(id="escalate", description="the customer is angry or demands a manager"),
            RouteDef(id="general", description="anything else"),
        ],
        instructions=(
            "Read the customer message and decide which team should handle it. "
            "Prefer a specific route over general when the intent is clear."
        ),
    )


def _request_payload(message: str = "I want a refund for an order that never arrived.") -> dict:
    payload = {
        "message": message,
        "provider": _PROVIDER,
        "api_key": _API_KEY,
        "agent": _support_blueprint().model_dump(),
    }
    if _MODEL:
        payload["model"] = _MODEL
    return payload


@_skip
async def test_run_analysis_produces_a_trace_record():
    model = _MODEL or PROVIDERS[_PROVIDER].default_model
    res = await run_analysis(
        "I want a refund for an order that never arrived.",
        provider=_PROVIDER,
        model=model,
        api_key=_API_KEY,
        agent=_support_blueprint(),
    )

    assert res["original_route"] in ("refund", "order_status", "escalate", "general")
    assert 0.0 <= res["entropy_score"] <= 1.0
    assert res["stability"] in ("confident", "boundary", "fragile")
    assert set(res["raw_contrasts"]) == {"similar", "neutral", "opposite"}
    assert set(res["raw_outputs"]) == {"similar", "neutral", "opposite"}
    assert res["agent_name"] == "Support router"
    assert res["candidate_routes"] == ["refund", "order_status", "escalate", "general"]
    assert res["provider"] == _PROVIDER
    assert res["model"] == model
    assert "analysis_overhead" in res
    assert "cached" not in res


@_skip
def test_analyse_endpoint_runs_and_is_not_cached():
    with TestClient(app) as client:
        first = client.post("/api/analyse", json=_request_payload())
        assert first.status_code == 200, first.text
        body = first.json()
        assert body["stability"] in ("confident", "boundary", "fragile")
        assert "cached" not in body

        second = client.post("/api/analyse", json=_request_payload())
        assert second.status_code == 200
        assert "cached" not in second.json()


def test_config_endpoint_shape():
    # No key required for the config contract.
    with TestClient(app) as client:
        cfg = client.get("/api/config").json()
    ids = [p["id"] for p in cfg["providers"]]
    assert ids == ["anthropic", "openai", "groq", "openrouter", "google"]
    assert cfg["byok"] is True
    assert cfg["max_message_chars"] == 600


def test_analyse_rejects_missing_key_without_network():
    payload = {
        "message": "hello",
        "provider": _PROVIDER,
        "agent": _support_blueprint().model_dump(),
    }
    with TestClient(app) as client:
        response = client.post("/api/analyse", json=payload)
    assert response.status_code == 422
