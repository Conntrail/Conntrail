"""
Tests for the conntrail CLI (fixtures, gate, report stub).
"""
from __future__ import annotations

import json

import pytest

from conntrail import cli
from conntrail.fixtures import write_fixture_bundle
from conntrail.record import TraceRecord
from tests.fixtures.trace_records import make_trace_payload


def _record(node_id: str = "router", entropy: float = 0.1) -> TraceRecord:
    return TraceRecord.from_dict(
        make_trace_payload(
            node_id=node_id,
            entropy_score=entropy,
            stability=TraceRecord.stability_label(entropy),
        )
    )


def _harness_ok() -> list[TraceRecord]:
    return [_record("router", 0.1), _record("classifier", 0.8)]


def _harness_bad() -> list:
    return ["not-a-record"]


def _bundle(tmp_path):
    out = tmp_path / "bundle.json"
    write_fixture_bundle([_record("router", 0.1), _record("classifier", 0.8)], out)
    return out


def test_fixtures_command_writes_bundle(tmp_path):
    out = tmp_path / "bundle.json"
    rc = cli.main(["fixtures", "--harness", "tests.unit.test_cli:_harness_ok", "--out", str(out)])

    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert len(payload["records"]) == 2
    assert payload["generated_at"]


def test_fixtures_command_rejects_non_records(tmp_path):
    with pytest.raises(TypeError):
        cli.main(
            [
                "fixtures",
                "--harness",
                "tests.unit.test_cli:_harness_bad",
                "--out",
                str(tmp_path / "b.json"),
            ]
        )


def test_gate_passes_below_threshold(tmp_path, capsys):
    rc = cli.main(["gate", "--input", str(_bundle(tmp_path)), "--threshold", "0.9"])
    assert rc == 0
    assert "0 breach" in capsys.readouterr().out


def test_gate_fails_above_threshold(tmp_path, capsys):
    rc = cli.main(["gate", "--input", str(_bundle(tmp_path)), "--threshold", "0.6"])
    assert rc == 1
    assert "1 breach" in capsys.readouterr().out


def test_gate_json_summary(tmp_path, capsys):
    rc = cli.main(["gate", "--input", str(_bundle(tmp_path)), "--threshold", "0.6", "--json"])
    assert rc == 1
    summary = json.loads(capsys.readouterr().out)
    assert summary["passed"] is False
    assert summary["records_checked"] == 2
    assert summary["breaches"][0]["node_id"] == "classifier"


def test_gate_stability_filter(tmp_path):
    # classifier is fragile (0.8); filtering to confident skips it -> pass.
    rc = cli.main(
        ["gate", "--input", str(_bundle(tmp_path)), "--threshold", "0.6", "--stability", "confident"]
    )
    assert rc == 0


def test_report_ai_act_is_not_implemented(capsys):
    rc = cli.main(["report", "--kind", "ai-act"])
    assert rc == 2
    assert "not implemented" in capsys.readouterr().err


def test_report_offline_bundle_writes_html(tmp_path):
    bundle = {
        "cost_summary": {
            "nodes": [
                {
                    "node_id": "router",
                    "trace_count": 2,
                    "llm_call_count": 4,
                    "input_tokens": 4000,
                    "output_tokens": 100,
                    "cached_input_tokens": 3000,
                    "cache_write_tokens": 0,
                    "total_cost_usd": 0.012,
                    "mean_cost_usd": 0.006,
                    "mean_latency_ms": 120.0,
                    "cache_hit_ratio": 0.75,
                    "cost_warning_count": 1,
                }
            ],
            "shared_prompt_blocks": [],
            "scanned_traces": 2,
        },
        "traces": [
            {
                "node_id": "router",
                "cost_findings": [
                    {
                        "dimension": "cache_efficiency",
                        "severity": "warning",
                        "evidence": "low hit rate",
                        "recommendation": "enable caching",
                    }
                ],
            }
        ],
    }
    bundle_path = tmp_path / "bundle.json"
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
    out = tmp_path / "audit.html"

    rc = cli.main(["report", "--kind", "cost", "--bundle", str(bundle_path), "--out", str(out)])
    assert rc == 0
    assert out.exists()
    html = out.read_text(encoding="utf-8")
    assert "LLM cost audit" in html
    assert "cache_efficiency" in html


def test_report_offline_fixture_bundle_fallback(tmp_path):
    # A plain fixture bundle (records only) gets a synthetic cost_summary.
    from conntrail.fixtures import write_fixture_bundle

    write_fixture_bundle([_record("router", 0.1)], tmp_path / "fixtures.json")
    out = tmp_path / "audit.html"
    rc = cli.main(
        [
            "report",
            "--kind",
            "cost",
            "--bundle",
            str(tmp_path / "fixtures.json"),
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    assert "LLM cost audit" in out.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# conntrail suggest
# ---------------------------------------------------------------------------


class _FakeSuggestionAdapter:
    input_keys = ("case",)
    output_field = "resolution"

    def run(self, instructions, inputs, config):
        return {"resolution": "refund"}

    def metric(self, gold, output):
        return 1.0


def _fake_suggestion_task():
    from conntrail.gepa import PromptTarget, SuggestionTask

    return SuggestionTask(
        target=PromptTarget(name="policy.instructions", instructions="old prompt"),
        adapter=_FakeSuggestionAdapter(),
        trainset=[{"case": "train", "resolution": "refund"}],
        valset=[{"case": "val", "resolution": "refund"}],
        holdout=[{"case": f"hold-{i}", "resolution": "refund"} for i in range(5)],
        gepa_kwargs={"max_metric_calls": 5},
        cost_weight=0.2,
        alpha=0.05,
        min_holdout=5,
    )


def _suggest_harness_ok():
    return _fake_suggestion_task()


def _suggest_harness_bad():
    return {"not": "a SuggestionTask"}


def _suggest_harness_raises():
    raise RuntimeError("harness exploded")


def _fake_suggestion(status: str = "recommended", diff: str = "-old\n+new"):
    from conntrail.gepa import PromptSuggestion

    return PromptSuggestion(
        suggestion_id="s-1",
        run_id="run-1",
        target_name="policy.instructions",
        baseline_prompt="old",
        suggested_prompt="new",
        diff=diff,
        status=status,
        rationale="Holdout improved.",
        metrics={"seed": {"attempts": 1}, "candidate": {"attempts": 2}},
        constraints={"settings": {}, "violations": []},
        holdout={"n": 5, "baseline_mean": 0.0, "candidate_mean": 1.0, "delta": 1.0, "p_value": 0.03125, "alpha": 0.05},
        gate={"passed": status == "recommended", "reasons": []},
        created_at="2026-12-22T00:00:00+00:00",
        schema_version="1",
        manifest={"split_sizes": {"trainset": 1, "valset": 1, "holdout": 5}},
    )


class _FakeAttemptTrace:
    def to_dict(self):
        return {"trace_id": "t1"}


class _FakeAttempt:
    attempt_id = "a1"
    prompt_candidate = "old prompt"
    scalar_score = 1.0
    traces = [_FakeAttemptTrace()]
    token_usage = {"input_tokens": 10, "output_tokens": 2}
    total_cost_usd = 0.003
    mean_latency_ms = 12.5


def _install_fake_pipeline(monkeypatch, suggestion, *, emit_attempt=True):
    import conntrail.gepa as gepa

    captured: dict = {}

    class FakePipeline:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def run(self):
            if emit_attempt and captured.get("on_attempt_scored") is not None:
                captured["on_attempt_scored"](_FakeAttempt())
            return suggestion

    monkeypatch.setattr(gepa, "PromptSuggestionPipeline", FakePipeline)
    return captured


def test_suggest_recommended_writes_json_and_diff_and_exits_zero(
    tmp_path, monkeypatch, capsys
):
    _install_fake_pipeline(monkeypatch, _fake_suggestion("recommended"))
    out = tmp_path / "nested" / "suggestion.json"
    diff = tmp_path / "nested" / "suggestion.diff"

    rc = cli.main(
        [
            "suggest",
            "--harness",
            "tests.unit.test_cli:_suggest_harness_ok",
            "--out",
            str(out),
            "--diff-out",
            str(diff),
        ]
    )

    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["status"] == "recommended"
    assert payload["suggested_prompt"] == "new"
    assert "+new" in diff.read_text(encoding="utf-8")
    assert "recommended" in capsys.readouterr().out.lower()


@pytest.mark.parametrize("status", ["rejected", "no_change"])
def test_suggest_non_recommended_exits_one(tmp_path, monkeypatch, status):
    _install_fake_pipeline(monkeypatch, _fake_suggestion(status, diff=""))
    out = tmp_path / "suggestion.json"
    diff = tmp_path / "suggestion.diff"

    rc = cli.main(
        [
            "suggest",
            "--harness",
            "tests.unit.test_cli:_suggest_harness_ok",
            "--out",
            str(out),
            "--diff-out",
            str(diff),
        ]
    )

    assert rc == 1
    assert json.loads(out.read_text(encoding="utf-8"))["status"] == status
    assert diff.exists()


def test_suggest_harness_error_returns_two(monkeypatch, capsys):
    _install_fake_pipeline(monkeypatch, _fake_suggestion())
    rc = cli.main(["suggest", "--harness", "tests.unit.test_cli:_suggest_harness_raises"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "harness exploded" in err
    assert "Traceback" not in err


def test_suggest_invalid_task_returns_two(monkeypatch, capsys):
    _install_fake_pipeline(monkeypatch, _fake_suggestion())
    rc = cli.main(["suggest", "--harness", "tests.unit.test_cli:_suggest_harness_bad"])
    assert rc == 2
    assert "SuggestionTask" in capsys.readouterr().err


def test_suggest_invalid_harness_target_returns_two(monkeypatch, capsys):
    _install_fake_pipeline(monkeypatch, _fake_suggestion())
    rc = cli.main(["suggest", "--harness", "not-a-module-callable"])
    assert rc == 2
    assert "module:callable" in capsys.readouterr().err


def test_suggest_posts_attempts_and_suggestion_when_collector_url_set(
    tmp_path, monkeypatch
):
    import httpx

    _install_fake_pipeline(monkeypatch, _fake_suggestion("recommended"))
    calls = []

    def fake_post(url, *, json=None, headers=None, timeout=None):
        calls.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        return httpx.Response(201, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)
    rc = cli.main(
        [
            "suggest",
            "--harness",
            "tests.unit.test_cli:_suggest_harness_ok",
            "--out",
            str(tmp_path / "s.json"),
            "--diff-out",
            str(tmp_path / "s.diff"),
            "--collector-url",
            "http://collector.test/",
            "--collector-api-key",
            "secret-123",
            "--run-id",
            "run-1",
        ]
    )

    assert rc == 0
    assert [c["url"] for c in calls] == [
        "http://collector.test/v1/gepa-attempts",
        "http://collector.test/v1/gepa-suggestions",
    ]
    for call in calls:
        assert call["headers"] == {"X-API-Key": "secret-123"}
    attempt_payload = calls[0]["json"]
    assert attempt_payload["run_id"] == "run-1"
    assert attempt_payload["attempt_id"] == "a1"
    assert attempt_payload["prompt_candidate"] == "old prompt"
    assert attempt_payload["scalar_score"] == 1.0
    assert attempt_payload["traces"] == [{"trace_id": "t1"}]
    assert attempt_payload["token_usage"] == {"input_tokens": 10, "output_tokens": 2}
    assert attempt_payload["cost_usd"] == 0.003
    assert attempt_payload["latency_ms"] == 12.5
    assert calls[1]["json"]["suggestion_id"] == "s-1"
    assert calls[1]["json"]["status"] == "recommended"
    assert calls[1]["json"]["schema_version"] == "1"
    assert calls[1]["json"]["manifest"] == {
        "split_sizes": {"trainset": 1, "valset": 1, "holdout": 5}
    }


def test_suggest_collector_failure_still_writes_local_output(
    tmp_path, monkeypatch, caplog
):
    import logging

    import httpx

    _install_fake_pipeline(monkeypatch, _fake_suggestion("recommended"))

    def fail_post(*args, **kwargs):
        raise httpx.ConnectError("collector down")

    monkeypatch.setattr(httpx, "post", fail_post)
    out = tmp_path / "s.json"
    diff = tmp_path / "s.diff"
    with caplog.at_level(logging.WARNING):
        rc = cli.main(
            [
                "suggest",
                "--harness",
                "tests.unit.test_cli:_suggest_harness_ok",
                "--out",
                str(out),
                "--diff-out",
                str(diff),
                "--collector-url",
                "http://collector.test",
            ]
        )

    assert rc == 0
    assert out.exists() and diff.exists()
    assert any("failed to persist gepa" in r.message for r in caplog.records)


def test_suggest_overrides_task_options(tmp_path, monkeypatch):
    captured = _install_fake_pipeline(monkeypatch, _fake_suggestion("recommended"))
    rc = cli.main(
        [
            "suggest",
            "--harness",
            "tests.unit.test_cli:_suggest_harness_ok",
            "--out",
            str(tmp_path / "s.json"),
            "--diff-out",
            str(tmp_path / "s.diff"),
            "--run-id",
            "run-xyz",
            "--alpha",
            "0.1",
            "--min-holdout",
            "7",
            "--cost-weight",
            "0.0",
            "--max-metric-calls",
            "13",
        ]
    )
    assert rc == 0
    assert captured["alpha"] == 0.1
    assert captured["min_holdout"] == 7
    assert captured["cost_weight"] == 0.0
    assert captured["gepa_kwargs"] == {"max_metric_calls": 13}
    assert captured["run_id"] == "run-xyz"
    assert captured["target"].name == "policy.instructions"
