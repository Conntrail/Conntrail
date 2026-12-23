"""
POST /v1/gepa-attempts, GET /v1/gepa-attempts?run_id=... — persists and
exposes CPE-GEPA run results (Phase 5's G2 live run), so Phase 4's D2
before/after panel has something to read.

A PromptAttemptRecord (src/conntrail/gepa/schema.py) has no run_id of its
own — one live run produces many attempts, and D2 needs to group them —
so run_id is supplied by the caller (run_live.py) alongside the attempt
payload, not part of PromptAttemptRecord's own shape.
"""
from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from conntrail_server.auth import require_api_key
from conntrail_server.models import TraceRecordModel

router = APIRouter(dependencies=[Depends(require_api_key)])


class GepaAttemptIn(BaseModel):
    run_id: str
    attempt_id: str
    prompt_candidate: str
    scalar_score: float | None = None
    traces: list[TraceRecordModel]
    # Optional attempt-level cost telemetry (stamped by the run harness when
    # the optimizing run captured cost; derivable from traces otherwise).
    token_usage: dict[str, int] | None = None
    cost_usd: float | None = None
    latency_ms: float | None = None

    def to_store_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "attempt_id": self.attempt_id,
            "prompt_candidate": self.prompt_candidate,
            "scalar_score": self.scalar_score,
            "traces": [t.model_dump() for t in self.traces],
            "token_usage": self.token_usage,
            "cost_usd": self.cost_usd,
            "latency_ms": self.latency_ms,
        }


class GepaAttemptIngestResponse(BaseModel):
    attempt_id: str


class GepaAttemptOut(BaseModel):
    run_id: str
    attempt_id: str
    prompt_candidate: str
    scalar_score: float | None
    traces: list[TraceRecordModel]
    token_usage: dict[str, int] | None = None
    cost_usd: float | None = None
    latency_ms: float | None = None


class GepaAttemptListResponse(BaseModel):
    run_id: str
    attempts: list[GepaAttemptOut]


class GepaSuggestionIn(BaseModel):
    suggestion_id: str
    run_id: str
    target_name: str
    baseline_prompt: str
    suggested_prompt: str
    diff: str
    status: Literal["recommended", "rejected", "no_change"]
    rationale: str
    metrics: dict[str, Any]
    constraints: dict[str, Any]
    holdout: dict[str, Any]
    gate: dict[str, Any]
    created_at: str | None = None
    schema_version: str = "1"
    manifest: dict[str, Any] = Field(default_factory=dict)

    def to_store_dict(self) -> dict[str, Any]:
        return self.model_dump()


class GepaSuggestionIngestResponse(BaseModel):
    suggestion_id: str


class GepaSuggestionOut(BaseModel):
    suggestion_id: str
    run_id: str
    target_name: str
    baseline_prompt: str
    suggested_prompt: str
    diff: str
    status: Literal["recommended", "rejected", "no_change"]
    rationale: str
    metrics: dict[str, Any]
    constraints: dict[str, Any]
    holdout: dict[str, Any]
    gate: dict[str, Any]
    created_at: str
    schema_version: str = "1"
    manifest: dict[str, Any] = Field(default_factory=dict)


class GepaSuggestionListResponse(BaseModel):
    run_id: str
    suggestions: list[GepaSuggestionOut]


class GepaRunSummary(BaseModel):
    run_id: str
    latest_at: str | None = None
    target_name: str | None = None
    status: Literal["recommended", "rejected", "no_change"] | None = None
    attempt_count: int = 0
    suggestion_count: int = 0
    node_ids: list[str] = Field(default_factory=list)


class GepaRunListResponse(BaseModel):
    runs: list[GepaRunSummary]


@router.post("/v1/gepa-attempts", status_code=201, response_model=GepaAttemptIngestResponse)
async def ingest_gepa_attempt(
    payload: GepaAttemptIn, request: Request
) -> GepaAttemptIngestResponse:
    attempt_id = request.app.state.store.insert_gepa_attempt(payload.to_store_dict())
    return GepaAttemptIngestResponse(attempt_id=attempt_id)


@router.get("/v1/gepa-attempts", response_model=GepaAttemptListResponse)
async def list_gepa_attempts(
    request: Request, run_id: str = Query(...)
) -> GepaAttemptListResponse:
    rows = request.app.state.store.list_gepa_attempts(run_id)
    if not rows:
        raise HTTPException(status_code=404, detail=f"no attempts found for run_id={run_id!r}")
    return GepaAttemptListResponse(
        run_id=run_id,
        attempts=[GepaAttemptOut(**row) for row in rows],
    )


@router.post(
    "/v1/gepa-suggestions", status_code=201, response_model=GepaSuggestionIngestResponse
)
async def ingest_gepa_suggestion(
    payload: GepaSuggestionIn, request: Request
) -> GepaSuggestionIngestResponse:
    suggestion_id = request.app.state.store.insert_gepa_suggestion(payload.to_store_dict())
    return GepaSuggestionIngestResponse(suggestion_id=suggestion_id)


@router.get("/v1/gepa-suggestions", response_model=GepaSuggestionListResponse)
async def list_gepa_suggestions(
    request: Request, run_id: str = Query(...)
) -> GepaSuggestionListResponse:
    rows = request.app.state.store.list_gepa_suggestions(run_id)
    if not rows:
        raise HTTPException(
            status_code=404, detail=f"no suggestions found for run_id={run_id!r}"
        )
    return GepaSuggestionListResponse(
        run_id=run_id,
        suggestions=[GepaSuggestionOut(**row) for row in rows],
    )


@router.get("/v1/gepa-runs", response_model=GepaRunListResponse)
async def list_gepa_runs(
    request: Request, limit: int = Query(5, ge=1, le=50)
) -> GepaRunListResponse:
    rows = request.app.state.store.list_recent_gepa_runs(limit=limit)
    return GepaRunListResponse(runs=[GepaRunSummary(**row) for row in rows])
