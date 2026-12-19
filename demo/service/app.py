"""
FastAPI app for the Conntrail live demo.

POST /api/analyse  {message, provider, model?, api_key, agent, turnstile_token?}
  -> a TraceRecord-shaped analysis of one routing decision.
GET  /api/config   -> providers, BYOK flag, limits.
GET  /healthz      -> liveness.

The demo is bring-your-own-key only: every analysis uses the visitor's own
provider, model and API key for that request. Keys are never stored or logged.
"""
from __future__ import annotations

import asyncio
import os
from typing import Any, Literal

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, SecretStr, field_validator

from demo.service.models import PROVIDERS, provider_configs
from demo.service.router import AgentBlueprint
from demo.service.runner import run_analysis

MAX_MESSAGE_CHARS = 600
ANALYSIS_TIMEOUT_S = float(os.getenv("DEMO_ANALYSIS_TIMEOUT_S", "60"))

ProviderId = Literal["anthropic", "openai", "groq", "openrouter", "google"]

app = FastAPI(title="Conntrail Live Demo")

_origins = os.getenv(
    "ALLOWED_ORIGINS",
    "https://conntrail.ibzie.dev,http://localhost:8090,http://127.0.0.1:8090",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in _origins.split(",") if o.strip()],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
    max_age=600,
)


class AnalyseRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=MAX_MESSAGE_CHARS)
    provider: ProviderId
    model: str | None = Field(default=None, max_length=200)
    api_key: SecretStr
    agent: AgentBlueprint
    turnstile_token: str | None = None

    @field_validator("api_key")
    @classmethod
    def _key_min_length(cls, value: SecretStr) -> SecretStr:
        if len(value.get_secret_value().strip()) < 8:
            raise ValueError("api_key must be at least 8 characters")
        return value


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


async def _verify_turnstile(token: str | None, ip: str) -> bool:
    secret = os.getenv("TURNSTILE_SECRET")
    if not secret:
        return True
    if not token:
        return False
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.post(
            "https://challenges.cloudflare.com/turnstile/v0/siteverify",
            data={"secret": secret, "response": token, "remoteip": ip},
        )
    return bool(resp.json().get("success"))


def _provider_error(exc: Exception) -> tuple[int, str]:
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        name = type(current).__name__.lower()
        status = getattr(current, "status_code", None)
        if "authentication" in name or "permission" in name or status in (401, 403):
            return 400, "The provider rejected that API key. Check the key and try again."
        if "ratelimit" in name or "rate_limit" in name or status == 429:
            return 429, "The provider rate-limited this key. Wait a moment and try again."
        current = (
            getattr(current, "__cause__", None)
            or getattr(current, "__context__", None)
            or getattr(current, "original_error", None)
        )
    return (
        502,
        f"Analysis failed ({type(exc).__name__}). Check your key, model, and provider "
        "status, then try again.",
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return validation errors without echoing submitted values (API keys)."""
    errors = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ()) if part != "body")
        errors.append(
            {
                "loc": loc,
                "msg": str(err.get("msg", "Invalid value")),
                "type": str(err.get("type", "value_error")),
            }
        )
    first = errors[0] if errors else {"loc": "", "msg": "Invalid request"}
    msg = first["msg"]
    if msg.startswith("Value error, "):
        msg = msg[len("Value error, ") :]
    message = f"{first['loc']}: {msg}" if first["loc"] else msg
    return JSONResponse({"error": message, "detail": errors}, status_code=422)


@app.get("/")
async def root() -> dict[str, str]:
    return {"service": "conntrail-demo", "docs": "/api/config"}


@app.get("/healthz")
async def healthz() -> dict[str, Any]:
    return {"status": "ok"}


@app.get("/api/config")
async def config() -> dict[str, Any]:
    return {
        "providers": provider_configs(),
        "byok": True,
        "max_message_chars": MAX_MESSAGE_CHARS,
        "turnstile_site_key": os.getenv("TURNSTILE_SITE_KEY"),
    }


@app.post("/api/analyse")
async def analyse(payload: AnalyseRequest, request: Request) -> JSONResponse:
    message = payload.message.strip()
    if not message:
        return JSONResponse({"error": "Message cannot be empty."}, status_code=400)

    ip = _client_ip(request)
    if not await _verify_turnstile(payload.turnstile_token, ip):
        return JSONResponse({"error": "Bot verification failed."}, status_code=403)

    api_key = payload.api_key.get_secret_value().strip()
    requested_model = (payload.model or "").strip()
    model = requested_model or PROVIDERS[payload.provider].default_model

    try:
        result = await asyncio.wait_for(
            run_analysis(
                message=message,
                provider=payload.provider,
                model=model,
                api_key=api_key,
                agent=payload.agent,
            ),
            timeout=ANALYSIS_TIMEOUT_S,
        )
    except TimeoutError:
        return JSONResponse(
            {
                "error": (
                    f"Analysis timed out after {ANALYSIS_TIMEOUT_S:g}s waiting for the "
                    "provider. It may be rate-limiting or slow; wait a moment and try again."
                )
            },
            status_code=504,
        )
    except Exception as exc:  # provider/network errors: keep the demo responsive
        status_code, error = _provider_error(exc)
        return JSONResponse({"error": error}, status_code=status_code)

    return JSONResponse(result)
