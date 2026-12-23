"""End-to-end artifact -> collector -> dashboard contract test."""
from __future__ import annotations

from fastapi.testclient import TestClient

from conntrail.gepa import PromptSuggestion
from conntrail_dashboard.app import create_app as create_dashboard_app
from conntrail_server.app import create_app as create_collector_app


class LocalCollectorClient:
    def __init__(self, collector):
        self.collector = collector

    async def get_gepa_attempts(self, run_id):
        resp = self.collector.get("/v1/gepa-attempts", params={"run_id": run_id})
        return None if resp.status_code == 404 else resp.json()

    async def get_gepa_suggestions(self, run_id):
        resp = self.collector.get("/v1/gepa-suggestions", params={"run_id": run_id})
        return None if resp.status_code == 404 else resp.json()


def test_suggestion_round_trips_through_collector_and_dashboard(tmp_path, monkeypatch):
    monkeypatch.delenv("COLLECTOR_API_KEY", raising=False)
    collector_app = create_collector_app(tmp_path / "traces.sqlite3")
    with TestClient(collector_app) as collector:
        suggestion = PromptSuggestion(
            suggestion_id="s-e2e",
            run_id="run-e2e",
            target_name="policy.instructions",
            baseline_prompt="old prompt",
            suggested_prompt="new prompt",
            diff="--- current/policy.instructions\n+++ suggested/policy.instructions\n-old prompt\n+new prompt",
            status="recommended",
            rationale="Holdout improved.",
            metrics={"seed": {"attempts": 1}, "candidate": {"attempts": 2}},
            constraints={"settings": {}, "violations": []},
            holdout={"n": 24, "baseline_mean": 0.5, "candidate_mean": 1.0, "delta": 0.5, "p_value": 0.01, "alpha": 0.05, "passed": True},
            gate={"passed": True, "reasons": []},
            created_at="2026-12-23T00:00:00+00:00",
            schema_version="1",
            manifest={
                "schema_version": "1",
                "split_sizes": {"trainset": 18, "valset": 6, "holdout": 24},
                "split_sha256": {"trainset": "a" * 64, "valset": "b" * 64, "holdout": "c" * 64},
                "reflection_model": "openrouter/deepseek/deepseek-v4.1-flash",
                "budget": {"max_metric_calls": 48},
            },
        )
        payload = suggestion.to_dict()
        assert collector.post("/v1/gepa-suggestions", json=payload).status_code == 201
        fetched = collector.get(
            "/v1/gepa-suggestions", params={"run_id": "run-e2e"}
        ).json()["suggestions"][0]
        assert fetched["schema_version"] == "1"
        assert fetched["manifest"] == payload["manifest"]

        dashboard_app = create_dashboard_app(
            collector_client=LocalCollectorClient(collector)
        )
        with TestClient(dashboard_app) as dashboard:
            resp = dashboard.get("/before-after", params={"run_id": "run-e2e"})
        assert resp.status_code == 200
        body = resp.text
        assert "recommended" in body
        assert "-old prompt" in body
        assert "+new prompt" in body
        assert "schema v1" in body
        assert "Run manifest" in body
        assert "splits 18/6/24" in body
