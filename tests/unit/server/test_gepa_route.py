"""
Tests for POST/GET /v1/gepa-attempts (G3).
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from conntrail_server.app import create_app
from tests.fixtures.trace_records import make_trace_payload


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.delenv("COLLECTOR_API_KEY", raising=False)
    app = create_app(tmp_path / "traces.sqlite3")
    with TestClient(app) as c:
        yield c


def _attempt_payload(*, run_id="run-1", attempt_id="attempt-1", scalar_score=0.5, num_traces=1):
    return {
        "run_id": run_id,
        "attempt_id": attempt_id,
        "prompt_candidate": "Classify the message into a category.",
        "scalar_score": scalar_score,
        "traces": [make_trace_payload() for _ in range(num_traces)],
    }


def test_post_returns_201_with_attempt_id(client):
    payload = _attempt_payload()
    resp = client.post("/v1/gepa-attempts", json=payload)
    assert resp.status_code == 201
    assert resp.json() == {"attempt_id": "attempt-1"}


def test_get_by_run_id_round_trips(client):
    payload = _attempt_payload(num_traces=2)
    client.post("/v1/gepa-attempts", json=payload)

    resp = client.get("/v1/gepa-attempts", params={"run_id": "run-1"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["run_id"] == "run-1"
    assert len(body["attempts"]) == 1
    attempt = body["attempts"][0]
    assert attempt["attempt_id"] == "attempt-1"
    assert attempt["prompt_candidate"] == payload["prompt_candidate"]
    assert attempt["scalar_score"] == 0.5
    assert len(attempt["traces"]) == 2
    assert attempt["traces"][0]["raw_contrasts"] == payload["traces"][0]["raw_contrasts"]


def test_get_filters_by_run_id(client):
    client.post("/v1/gepa-attempts", json=_attempt_payload(run_id="run-a", attempt_id="a1"))
    client.post("/v1/gepa-attempts", json=_attempt_payload(run_id="run-b", attempt_id="b1"))

    resp = client.get("/v1/gepa-attempts", params={"run_id": "run-a"})
    body = resp.json()
    assert [a["attempt_id"] for a in body["attempts"]] == ["a1"]


def test_get_preserves_insertion_order_within_a_run(client):
    for i in range(3):
        client.post(
            "/v1/gepa-attempts", json=_attempt_payload(run_id="run-1", attempt_id=f"a{i}")
        )
    resp = client.get("/v1/gepa-attempts", params={"run_id": "run-1"})
    body = resp.json()
    assert [a["attempt_id"] for a in body["attempts"]] == ["a0", "a1", "a2"]


def test_get_unknown_run_id_returns_404(client):
    resp = client.get("/v1/gepa-attempts", params={"run_id": "does-not-exist"})
    assert resp.status_code == 404


def test_reposting_same_attempt_id_updates_in_place(client):
    """GEPA can legitimately re-score the same attempt (e.g. re-evaluating an
    accepted candidate against the full valset) — a second POST with the
    same attempt_id must not error, and must reflect the latest score."""
    client.post("/v1/gepa-attempts", json=_attempt_payload(scalar_score=0.0))
    resp = client.post("/v1/gepa-attempts", json=_attempt_payload(scalar_score=1.0))
    assert resp.status_code == 201

    body = client.get("/v1/gepa-attempts", params={"run_id": "run-1"}).json()
    assert len(body["attempts"]) == 1
    assert body["attempts"][0]["scalar_score"] == 1.0


def test_null_scalar_score_round_trips(client):
    payload = _attempt_payload(scalar_score=None)
    client.post("/v1/gepa-attempts", json=payload)
    resp = client.get("/v1/gepa-attempts", params={"run_id": "run-1"})
    assert resp.json()["attempts"][0]["scalar_score"] is None


def test_attempt_cost_fields_round_trip(client):
    payload = _attempt_payload()
    payload["token_usage"] = {"input_tokens": 400, "output_tokens": 40}
    payload["cost_usd"] = 0.002
    payload["latency_ms"] = 33.0
    resp = client.post("/v1/gepa-attempts", json=payload)
    assert resp.status_code == 201

    fetched = client.get("/v1/gepa-attempts", params={"run_id": "run-1"}).json()
    attempt = fetched["attempts"][0]
    assert attempt["token_usage"] == {"input_tokens": 400, "output_tokens": 40}
    assert attempt["cost_usd"] == 0.002
    assert attempt["latency_ms"] == 33.0


def test_attempt_without_cost_fields_defaults_to_none(client):
    client.post("/v1/gepa-attempts", json=_attempt_payload())
    fetched = client.get("/v1/gepa-attempts", params={"run_id": "run-1"}).json()
    attempt = fetched["attempts"][0]
    assert attempt["token_usage"] is None
    assert attempt["cost_usd"] is None
    assert attempt["latency_ms"] is None


# ---------------------------------------------------------------------------
# GEPA suggestions
# ---------------------------------------------------------------------------


def _suggestion_payload(*, run_id="run-1", suggestion_id="s-1", status="recommended"):
    return {
        "suggestion_id": suggestion_id,
        "run_id": run_id,
        "target_name": "policy.instructions",
        "baseline_prompt": "old prompt",
        "suggested_prompt": "new prompt",
        "diff": "--- current/policy.instructions\n+++ suggested/policy.instructions\n-old prompt\n+new prompt",
        "status": status,
        "rationale": "Holdout improved.",
        "metrics": {"seed": {"attempts": 1}, "candidate": {"attempts": 2}},
        "constraints": {"settings": {"max_chars": 100}, "violations": []},
        "holdout": {"n": 5, "delta": 0.5, "p_value": 0.03125},
        "gate": {"passed": status == "recommended", "reasons": []},
        "created_at": "2026-12-22T00:00:00+00:00",
    }


def test_post_suggestion_returns_201_and_round_trips(client):
    payload = _suggestion_payload()
    resp = client.post("/v1/gepa-suggestions", json=payload)
    assert resp.status_code == 201
    assert resp.json() == {"suggestion_id": "s-1"}

    fetched = client.get("/v1/gepa-suggestions", params={"run_id": "run-1"})
    assert fetched.status_code == 200
    body = fetched.json()
    assert body["run_id"] == "run-1"
    assert len(body["suggestions"]) == 1
    suggestion = body["suggestions"][0]
    assert suggestion["suggestion_id"] == "s-1"
    assert suggestion["target_name"] == "policy.instructions"
    assert suggestion["status"] == "recommended"
    assert suggestion["metrics"] == payload["metrics"]
    assert suggestion["constraints"] == payload["constraints"]
    assert suggestion["holdout"] == payload["holdout"]
    assert suggestion["gate"] == payload["gate"]
    assert suggestion["created_at"] == payload["created_at"]


def test_get_suggestions_filters_by_run_id(client):
    client.post("/v1/gepa-suggestions", json=_suggestion_payload(run_id="run-a", suggestion_id="s-a"))
    client.post("/v1/gepa-suggestions", json=_suggestion_payload(run_id="run-b", suggestion_id="s-b"))
    resp = client.get("/v1/gepa-suggestions", params={"run_id": "run-a"})
    assert [s["suggestion_id"] for s in resp.json()["suggestions"]] == ["s-a"]


def test_get_suggestions_unknown_run_returns_404(client):
    resp = client.get("/v1/gepa-suggestions", params={"run_id": "nope"})
    assert resp.status_code == 404


def test_post_suggestion_rejects_invalid_status(client):
    resp = client.post(
        "/v1/gepa-suggestions", json=_suggestion_payload(status="maybe")
    )
    assert resp.status_code == 422


def test_reposting_suggestion_updates_in_place(client):
    client.post("/v1/gepa-suggestions", json=_suggestion_payload(status="rejected"))
    resp = client.post("/v1/gepa-suggestions", json=_suggestion_payload(status="recommended"))
    assert resp.status_code == 201
    body = client.get("/v1/gepa-suggestions", params={"run_id": "run-1"}).json()
    assert len(body["suggestions"]) == 1
    assert body["suggestions"][0]["status"] == "recommended"


def test_suggestions_require_api_key_when_enabled(tmp_path, monkeypatch):
    monkeypatch.setenv("COLLECTOR_API_KEY", "secret-123")
    app = create_app(tmp_path / "traces.sqlite3")
    with TestClient(app) as auth_client:
        payload = _suggestion_payload()
        assert auth_client.post("/v1/gepa-suggestions", json=payload).status_code == 401
        assert auth_client.get("/v1/gepa-suggestions", params={"run_id": "run-1"}).status_code == 401
        headers = {"X-API-Key": "secret-123"}
        assert auth_client.post("/v1/gepa-suggestions", json=payload, headers=headers).status_code == 201
        assert auth_client.get(
            "/v1/gepa-suggestions", params={"run_id": "run-1"}, headers=headers
        ).status_code == 200


def test_suggestion_provenance_round_trips(client):
    payload = _suggestion_payload()
    payload["schema_version"] = "1"
    payload["manifest"] = {
        "split_sizes": {"trainset": 18, "valset": 6, "holdout": 24},
        "reflection_model": "openrouter/deepseek/deepseek-v4.1-flash",
    }
    assert client.post("/v1/gepa-suggestions", json=payload).status_code == 201
    got = client.get("/v1/gepa-suggestions", params={"run_id": "run-1"}).json()["suggestions"][0]
    assert got["schema_version"] == "1"
    assert got["manifest"] == payload["manifest"]


def test_legacy_suggestion_payload_defaults_provenance(client):
    payload = _suggestion_payload()
    assert "schema_version" not in payload and "manifest" not in payload
    assert client.post("/v1/gepa-suggestions", json=payload).status_code == 201
    got = client.get("/v1/gepa-suggestions", params={"run_id": "run-1"}).json()["suggestions"][0]
    assert got["schema_version"] == "1"
    assert got["manifest"] == {}


def test_recent_gepa_runs_lists_runs_newest_first_and_respects_limit(client):
    for i, target in enumerate(
        [
            "policy.instructions",
            "agent_squad_classifier.prompt_template",
            "airline.triage_agent.instructions",
        ]
    ):
        payload = _suggestion_payload(run_id=f"run-{i}", suggestion_id=f"s-{i}")
        payload["target_name"] = target
        payload["created_at"] = f"2026-12-23T10:0{i}:00+00:00"
        client.post("/v1/gepa-suggestions", json=payload)

    resp = client.get("/v1/gepa-runs", params={"limit": 2})
    assert resp.status_code == 200
    runs = resp.json()["runs"]
    assert [r["run_id"] for r in runs] == ["run-2", "run-1"]
    assert runs[0]["target_name"] == "airline.triage_agent.instructions"
    assert runs[0]["suggestion_count"] == 1
    assert runs[0]["attempt_count"] == 0
