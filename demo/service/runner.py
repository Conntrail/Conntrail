"""
Run the real Conntrail analysis for one message and one agent blueprint.

Uses the SDK's ContrastGenerator (1 call) and DivergenceAnalyser (4 node
re-runs) — exactly the path the library ships, not a reimplementation. The
visitor's provider, model and API key are passed explicitly for each request.
"""
from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

from conntrail.analyser import DivergenceAnalyser
from conntrail.contrast import ContrastGenerator
from conntrail.cost import build_analysis_overhead
from conntrail.record import TraceRecord
from demo.service.models import build_chat_model
from demo.service.router import AgentBlueprint, make_router_node


def _node_id(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "agent"


async def run_analysis(
    message: str,
    *,
    provider: str,
    model: str,
    api_key: str,
    agent: AgentBlueprint,
) -> dict[str, Any]:
    """Run the real Conntrail analysis for one message and blueprint."""
    llm = build_chat_model(provider, model, api_key)
    generator = ContrastGenerator(llm=llm)
    contrasts = await generator.generate(message)

    analyser = DivergenceAnalyser()
    node_fn = make_router_node(llm, agent)
    result = await analyser.analyse(
        node_fn,
        {"message": message},
        contrasts,
        input_key="message",
        route_key="route",
    )

    overhead = build_analysis_overhead(
        re_run_usage=result.analysis_usage,
        re_run_models=result.analysis_models,
        re_run_latency_ms=result.analysis_latency_ms,
        retries=result.retries,
        contrast_usage=generator.last_usage,
        contrast_model=generator.last_model or model,
    )

    # Normalise -0.0 so the UI never renders "-0.00".
    entropy = round(result.entropy_score, 3) + 0.0
    stability = TraceRecord.stability_label(entropy)
    node_id = _node_id(agent.name)
    record = TraceRecord(
        trace_id=TraceRecord.make_id(),
        node_id=node_id,
        timestamp=datetime.now(UTC),
        original_input=message,
        original_route=result.original_route,
        entropy_score=entropy,
        stability=stability,
        attribution_dimension=result.attribution_dimension,
        plain_language_summary=TraceRecord.build_summary(
            node_id,
            result.original_route,
            stability,
            entropy,
            result.attribution_dimension,
            result.counterfactual_route,
        ),
        raw_contrasts=contrasts,
        raw_outputs=result.contrast_routes,
        counterfactual_route=result.counterfactual_route,
        analysis_overhead=overhead,
    )

    payload = record.to_dict()
    payload["agent_name"] = agent.name
    payload["candidate_routes"] = [route.id for route in agent.routes]
    payload["model"] = model
    payload["provider"] = provider
    return payload
