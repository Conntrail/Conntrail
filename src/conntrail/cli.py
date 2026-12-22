"""
Conntrail command-line interface.

Subcommands:
    fixtures   Freeze TraceRecords to a JSON bundle via a ``module:callable``
               harness (used to build the static website demo).
    gate       Fail (non-zero exit) when a captured fixture bundle contains a
               routing decision above an entropy threshold — a CI primitive.
    suggest    Run GEPA against a prompt target and emit a reviewable
               prompt-improvement suggestion (JSON + unified diff).
    report     Generate a report from collector data (cost audit).

The CLI is deliberately dependency-light so it can run inside CI and in the
static-site build without pulling the server or dashboard extras.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import uuid
from pathlib import Path

import httpx

from conntrail.fixtures import load_fixture_bundle, load_harness, write_fixture_bundle
from conntrail.record import TraceRecord

logger = logging.getLogger("conntrail.cli")

_STABILITY_LABELS = ("confident", "boundary", "fragile")


def _cmd_fixtures(args: argparse.Namespace) -> int:
    harness = load_harness(args.harness)
    records = harness()
    if not isinstance(records, list):
        raise TypeError(
            f"harness {args.harness!r} must return a list[TraceRecord], "
            f"got {type(records).__name__}"
        )
    for record in records:
        if not isinstance(record, TraceRecord):
            raise TypeError(
                f"harness {args.harness!r} returned a non-TraceRecord: {type(record).__name__}"
            )
    out = write_fixture_bundle(records, args.out)
    print(f"wrote {len(records)} record(s) to {out}")
    return 0


def _cmd_gate(args: argparse.Namespace) -> int:
    records = load_fixture_bundle(args.input)
    if args.stability:
        records = [r for r in records if r.get("stability") in args.stability]

    breaches = []
    for record in records:
        entropy = float(record.get("entropy_score") or 0.0)
        if entropy >= args.threshold:
            breaches.append(
                {
                    "node_id": record.get("node_id"),
                    "route": record.get("original_route"),
                    "entropy_score": entropy,
                    "stability": record.get("stability"),
                    "attribution_dimension": record.get("attribution_dimension"),
                    "counterfactual_route": record.get("counterfactual_route"),
                }
            )

    summary = {
        "input": str(args.input),
        "threshold": args.threshold,
        "records_checked": len(records),
        "breaches": breaches,
        "passed": not breaches,
    }
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(
            f"checked {len(records)} record(s) at threshold {args.threshold}: "
            f"{len(breaches)} breach(es)"
        )
        for breach in breaches:
            print(
                f"  - {breach['node_id']}: route={breach['route']} "
                f"entropy={breach['entropy_score']:.3f} ({breach['stability']}), "
                f"attribution={breach['attribution_dimension']}"
            )
    return 1 if breaches else 0


def _cmd_report(args: argparse.Namespace) -> int:
    if args.kind != "cost":
        print(
            f"conntrail report --kind {args.kind} is not implemented yet.",
            file=sys.stderr,
        )
        return 2

    from conntrail_client import CollectorClient
    from conntrail_reports import audit_data_from_bundle, build_audit_data, render_html, render_pdf

    if args.bundle is not None:
        import json

        bundle = json.loads(Path(args.bundle).read_text(encoding="utf-8"))
        # Accept either a cost-audit bundle ({"cost_summary","traces"}) or a
        # plain fixture bundle ({"records": [...]}).
        if "cost_summary" not in bundle and "records" in bundle:
            bundle = {"cost_summary": _summarize_records(bundle["records"]), "traces": bundle["records"]}
        data = audit_data_from_bundle(bundle)
    else:
        import asyncio

        client = CollectorClient(base_url=args.collector_url, api_key=args.api_key)
        bundle = asyncio.run(client.get_export(node_id=args.node_id, since=args.since, until=args.until))
        data = build_audit_data(
            cost_summary=bundle["cost_summary"],
            traces=bundle["traces"],
            source=f"collector:{args.collector_url or 'COLLECTOR_URL'}",
            generated_at=bundle.get("generated_at"),
        )

    out = Path(args.out)
    html = render_html(data)
    if out.suffix.lower() == ".pdf":
        try:
            render_pdf(data, out)
        except ImportError:
            out = out.with_suffix(".html")
            out.write_text(html, encoding="utf-8")
            print(
                "WeasyPrint not installed — wrote HTML instead; open it and "
                "print to PDF from the browser.",
                file=sys.stderr,
            )
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html, encoding="utf-8")
    print(f"wrote {args.kind} report to {out}")
    return 0


def _summarize_records(records: list[dict]) -> dict:
    """Build a minimal cost_summary from raw records (offline fallback)."""
    nodes: dict[str, dict] = {}
    shared: dict[str, set[str]] = {}
    for record in records:
        node_id = str(record.get("node_id", "unknown"))
        node = nodes.setdefault(
            node_id,
            {
                "node_id": node_id,
                "trace_count": 0,
                "llm_call_count": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "cached_input_tokens": 0,
                "cache_write_tokens": 0,
                "total_cost_usd": 0.0,
                "mean_cost_usd": None,
                "mean_latency_ms": None,
                "cache_hit_ratio": None,
                "cost_warning_count": 0,
            },
        )
        node["trace_count"] += 1
        usage = record.get("token_usage") or {}
        if usage:
            node["llm_call_count"] += int(usage.get("llm_call_count") or 0)
            node["input_tokens"] += int(usage.get("input_tokens") or 0)
            node["output_tokens"] += int(usage.get("output_tokens") or 0)
            node["cached_input_tokens"] += int(usage.get("cached_input_tokens") or 0)
            node["cache_write_tokens"] += int(usage.get("cache_write_tokens") or 0)
            for token_hash in usage.get("prompt_hashes") or []:
                shared.setdefault(token_hash, set()).add(node_id)
        if record.get("cost_usd") is not None:
            node["total_cost_usd"] += float(record["cost_usd"])
        node["cost_warning_count"] += sum(
            1 for f in (record.get("cost_findings") or []) if f.get("severity") == "warning"
        )
    for node in nodes.values():
        if node["input_tokens"]:
            node["cache_hit_ratio"] = round(node["cached_input_tokens"] / node["input_tokens"], 3)
        node["total_cost_usd"] = round(node["total_cost_usd"], 6)
    blocks = [
        {"hash": h, "node_ids": sorted(ids), "occurrences": len(ids)}
        for h, ids in shared.items()
        if len(ids) >= 2
    ]
    blocks.sort(key=lambda b: b["occurrences"], reverse=True)
    return {"nodes": list(nodes.values()), "shared_prompt_blocks": blocks[:20]}


def _post_json_with_warning(
    url: str, payload: dict, headers: dict[str, str], kind: str
) -> None:
    try:
        response = httpx.post(url, json=payload, headers=headers, timeout=10.0)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        logger.warning("conntrail: failed to persist gepa %s: %s", kind, exc)


def _cmd_suggest(args: argparse.Namespace) -> int:
    try:
        from conntrail.gepa import PromptSuggestionPipeline, SuggestionTask
    except Exception as exc:  # noqa: BLE001 - missing optional dspy/gepa extra
        print(f"conntrail suggest failed: {exc}", file=sys.stderr)
        return 2

    try:
        harness = load_harness(args.harness)
        task = harness()
    except Exception as exc:  # noqa: BLE001 - harness/user code errors fail closed
        print(f"conntrail suggest failed: {exc}", file=sys.stderr)
        return 2
    if not isinstance(task, SuggestionTask):
        print(
            "conntrail suggest failed: harness must return a SuggestionTask",
            file=sys.stderr,
        )
        return 2

    run_id = args.run_id or str(uuid.uuid4())
    collector_url = args.collector_url.rstrip("/") if args.collector_url else None
    headers = {"X-API-Key": args.collector_api_key} if args.collector_api_key else {}

    def post_attempt(attempt) -> None:
        if not collector_url:
            return
        payload = {
            "run_id": run_id,
            "attempt_id": attempt.attempt_id,
            "prompt_candidate": attempt.prompt_candidate,
            "scalar_score": attempt.scalar_score,
            "traces": [t.to_dict() for t in attempt.traces],
            "token_usage": attempt.token_usage,
            "cost_usd": attempt.total_cost_usd,
            "latency_ms": attempt.mean_latency_ms,
        }
        _post_json_with_warning(
            f"{collector_url}/v1/gepa-attempts", payload, headers, "attempt"
        )

    alpha = args.alpha if args.alpha is not None else task.alpha
    min_holdout = args.min_holdout if args.min_holdout is not None else task.min_holdout
    cost_weight = args.cost_weight if args.cost_weight is not None else task.cost_weight
    gepa_kwargs = dict(task.gepa_kwargs) if task.gepa_kwargs else None
    if args.max_metric_calls is not None:
        gepa_kwargs = dict(gepa_kwargs or {})
        gepa_kwargs["max_metric_calls"] = args.max_metric_calls

    try:
        pipeline = PromptSuggestionPipeline(
            target=task.target,
            adapter=task.adapter,
            trainset=task.trainset,
            valset=task.valset,
            holdout=task.holdout,
            gepa_kwargs=gepa_kwargs,
            base_conntrail_config=task.base_conntrail_config,
            cost_weight=cost_weight,
            alpha=alpha,
            min_holdout=min_holdout,
            run_id=run_id,
            on_attempt_scored=post_attempt if collector_url else None,
        )
        suggestion = pipeline.run()
    except Exception as exc:  # noqa: BLE001 - invalid task or pipeline failure
        print(f"conntrail suggest failed: {exc}", file=sys.stderr)
        return 2

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(suggestion.to_dict(), indent=2), encoding="utf-8")
    diff_out = Path(args.diff_out)
    diff_out.parent.mkdir(parents=True, exist_ok=True)
    diff_out.write_text(suggestion.diff, encoding="utf-8")

    if collector_url:
        _post_json_with_warning(
            f"{collector_url}/v1/gepa-suggestions",
            suggestion.to_dict(),
            headers,
            "suggestion",
        )

    print(f"Suggestion status: {suggestion.status} (wrote {out} and {diff_out})")
    return 0 if suggestion.status == "recommended" else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="conntrail", description="Conntrail CLI")
    parser.add_argument("--version", action="version", version="conntrail 0.1.0")
    sub = parser.add_subparsers(dest="command", required=True)

    fixtures = sub.add_parser("fixtures", help="freeze TraceRecords to a JSON bundle")
    fixtures.add_argument(
        "--harness",
        required=True,
        help="module:callable returning list[TraceRecord] (e.g. examples.website.build_fixtures:build)",
    )
    fixtures.add_argument("--out", required=True, type=Path, help="output JSON bundle path")
    fixtures.set_defaults(func=_cmd_fixtures)

    gate = sub.add_parser("gate", help="fail when a fixture bundle breaches an entropy threshold")
    gate.add_argument("--input", required=True, type=Path, help="fixture bundle JSON path")
    gate.add_argument(
        "--threshold",
        type=float,
        default=0.6,
        help="entropy threshold; records at or above it fail the gate (default: 0.6)",
    )
    gate.add_argument(
        "--stability",
        nargs="+",
        choices=_STABILITY_LABELS,
        help="only consider records with these stability labels",
    )
    gate.add_argument("--json", action="store_true", help="emit a machine-readable summary")
    gate.set_defaults(func=_cmd_gate)

    suggest = sub.add_parser(
        "suggest", help="run GEPA against a prompt target and emit a suggestion"
    )
    suggest.add_argument(
        "--harness",
        required=True,
        help="module:callable returning a SuggestionTask (configures LMs itself)",
    )
    suggest.add_argument(
        "--out",
        type=Path,
        default=Path("conntrail-suggestion.json"),
        help="where to write the suggestion JSON (default: conntrail-suggestion.json)",
    )
    suggest.add_argument(
        "--diff-out",
        type=Path,
        default=Path("conntrail-suggestion.diff"),
        help="where to write the unified diff (default: conntrail-suggestion.diff)",
    )
    suggest.add_argument("--collector-url", default=None)
    suggest.add_argument("--collector-api-key", default=None)
    suggest.add_argument("--run-id", default=None)
    suggest.add_argument("--alpha", type=float, default=None)
    suggest.add_argument("--min-holdout", type=int, default=None)
    suggest.add_argument("--max-metric-calls", type=int, default=None)
    suggest.add_argument("--cost-weight", type=float, default=None)
    suggest.set_defaults(func=_cmd_suggest)

    report = sub.add_parser("report", help="generate a report (cost audit)")
    report.add_argument("--kind", choices=("cost", "ai-act"), default="cost")
    report.add_argument("--collector-url", default=None)
    report.add_argument("--api-key", default=None)
    report.add_argument("--node-id", default=None)
    report.add_argument("--since", default=None)
    report.add_argument("--until", default=None)
    report.add_argument("--bundle", type=Path, default=None, help="offline fixture bundle")
    report.add_argument("--out", type=Path, default=Path("conntrail-report.html"))
    report.set_defaults(func=_cmd_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
