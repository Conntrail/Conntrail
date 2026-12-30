"""Unit tests for the live demo service (no network, no live LLM calls)."""
from __future__ import annotations

import pytest


def test_provider_registry_has_five_providers():
    from demo.service.models import PROVIDERS

    assert set(PROVIDERS) == {"anthropic", "openai", "groq", "openrouter", "google"}
    for spec in PROVIDERS.values():
        assert spec.id
        assert spec.label
        assert spec.default_model
        assert spec.key_prefix
        assert spec.get_key_url.startswith("https://")


def test_build_chat_model_passes_explicit_key_per_provider(monkeypatch):
    import langchain_anthropic
    import langchain_google_genai
    import langchain_groq
    import langchain_openai

    from demo.service.models import build_chat_model

    calls: list[tuple[str, dict]] = []

    def fake(name):
        def _factory(**kwargs):
            calls.append((name, kwargs))
            return f"{name}-model"

        return _factory

    monkeypatch.setattr(langchain_anthropic, "ChatAnthropic", fake("anthropic"))
    monkeypatch.setattr(langchain_openai, "ChatOpenAI", fake("openai"))
    monkeypatch.setattr(langchain_groq, "ChatGroq", fake("groq"))
    monkeypatch.setattr(langchain_google_genai, "ChatGoogleGenerativeAI", fake("google"))

    assert (
        build_chat_model("anthropic", "claude-test", "sk-ant-test")
        == "anthropic-model"
    )
    assert (
        build_chat_model("openai", "gpt-test", "sk-test")
        == "openai-model"
    )
    assert (
        build_chat_model("groq", "llama-test", "gsk_test")
        == "groq-model"
    )
    assert (
        build_chat_model("openrouter", "deepseek/test", "sk-or-test")
        == "openai-model"
    )
    assert (
        build_chat_model("google", "gemini-test", "AIza-test")
        == "google-model"
    )

    assert calls[0][0] == "anthropic"
    assert calls[0][1]["api_key"] == "sk-ant-test"
    assert calls[0][1]["model"] == "claude-test"
    assert calls[0][1]["temperature"] == 0.0

    assert calls[1][0] == "openai"
    assert calls[1][1]["api_key"] == "sk-test"
    assert calls[1][1]["stream_usage"] is True
    assert calls[1][1]["temperature"] == 0.0

    assert calls[2][0] == "groq"
    assert calls[2][1]["api_key"] == "gsk_test"

    assert calls[3][0] == "openai"
    assert calls[3][1]["api_key"] == "sk-or-test"
    assert calls[3][1]["base_url"] == "https://openrouter.ai/api/v1"
    assert calls[3][1]["stream_usage"] is True
    assert calls[3][1]["reasoning_effort"] == "none"

    assert calls[4][0] == "google"
    assert calls[4][1]["google_api_key"] == "AIza-test"
    assert calls[4][1]["model"] == "gemini-test"

    # API keys must come only from the explicit argument, never env lookup.
    with pytest.raises(ValueError):
        build_chat_model("unknown", "model", "key")


def test_provider_configs_returns_serializable_provider_rows():
    from demo.service.models import PROVIDERS, provider_configs

    rows = provider_configs()
    assert [r["id"] for r in rows] == list(PROVIDERS)
    assert {r["id"] for r in rows} == {"anthropic", "openai", "groq", "openrouter", "google"}
    for row in rows:
        assert set(row) == {"id", "label", "default_model", "key_prefix", "get_key_url"}


def _billing_blueprint():
    from demo.service.router import AgentBlueprint, RouteDef

    return AgentBlueprint(
        name="Ticket dispatcher",
        role="a support ticket dispatcher",
        routes=[
            RouteDef(id="billing", description="payment or invoice questions"),
            RouteDef(id="technical", description="bugs or API errors"),
        ],
        instructions="Read the message and route it to the right queue.",
    )


def test_build_system_prompt_renders_role_routes_and_reply_rule():
    from demo.service.router import build_system_prompt

    prompt = build_system_prompt(_billing_blueprint())

    assert "a support ticket dispatcher" in prompt
    assert "Read the message and route it to the right queue." in prompt
    assert "- billing: payment or invoice questions" in prompt
    assert "- technical: bugs or API errors" in prompt
    assert "Reply with ONLY the route id, in lowercase, and nothing else." in prompt
    assert "Valid routes: billing, technical." in prompt


def test_blueprint_rejects_duplicate_routes_and_bad_count():
    from pydantic import ValidationError

    from demo.service.router import AgentBlueprint, RouteDef

    def make(routes):
        return AgentBlueprint(
            name="Agent",
            instructions="Route carefully please.",
            routes=routes,
        )

    with pytest.raises(ValidationError):
        make([RouteDef(id="billing"), RouteDef(id="billing")])
    with pytest.raises(ValidationError):
        make([RouteDef(id="billing")])
    with pytest.raises(ValidationError):
        make([RouteDef(id=f"route_{i}") for i in range(7)])
    with pytest.raises(ValidationError):
        make([RouteDef(id="billing"), RouteDef(id="Refund Now")])


def test_parse_route_matches_custom_route_and_unknown_fallback():
    from demo.service.router import parse_route

    assert parse_route("I think billing.", ["billing", "technical"]) == "billing"
    assert parse_route("not sure", ["billing", "technical"]) == "unknown"


def test_make_router_node_uses_blueprint_prompt_and_custom_route():
    import asyncio
    from types import SimpleNamespace

    from demo.service.router import make_router_node

    captured = {}

    class FakeLLM:
        async def ainvoke(self, messages):
            captured["messages"] = messages
            return SimpleNamespace(content="technical")

    node = make_router_node(FakeLLM(), _billing_blueprint())
    result = asyncio.run(node({"message": "the API returns 500"}))

    assert result["route"] == "technical"
    assert result["message"] == "the API returns 500"
    system_msg, human_msg = captured["messages"]
    assert "Read the message and route it to the right queue." in system_msg.content
    assert "- technical: bugs or API errors" in system_msg.content
    assert human_msg.content == "the API returns 500"


def _analyse_payload(**overrides):
    payload = {
        "message": "my invoice is wrong",
        "provider": "openai",
        "api_key": "sk-test-secret-123",
        "agent": _billing_blueprint().model_dump(),
    }
    payload.update(overrides)
    return payload


def test_analyse_requires_api_key_and_agent():
    from fastapi.testclient import TestClient

    from demo.service.app import app

    client = TestClient(app)

    no_key = _analyse_payload()
    no_key.pop("api_key")
    assert client.post("/api/analyse", json=no_key).status_code == 422

    short = client.post("/api/analyse", json=_analyse_payload(api_key="abc"))
    assert short.status_code == 422
    assert "abc" not in short.text
    assert short.json().get("error")

    wrong_type = client.post(
        "/api/analyse", json=_analyse_payload(api_key=["sk-test-secret-123"])
    )
    assert wrong_type.status_code == 422
    assert "sk-test-secret-123" not in wrong_type.text
    assert wrong_type.json().get("error")

    no_agent = _analyse_payload()
    no_agent.pop("agent")
    assert client.post("/api/analyse", json=no_agent).status_code == 422

    assert (
        client.post("/api/analyse", json=_analyse_payload(provider="unknown")).status_code
        == 422
    )


def test_analyse_happy_path_uses_default_model_and_hides_key(monkeypatch):
    from unittest.mock import AsyncMock

    from fastapi.testclient import TestClient

    from demo.service import app as app_module
    from demo.service.models import PROVIDERS

    mocked = {"original_route": "billing", "entropy_score": 0.0}
    run_mock = AsyncMock(return_value=mocked)
    monkeypatch.setattr(app_module, "run_analysis", run_mock)
    client = TestClient(app_module.app)

    response = client.post("/api/analyse", json=_analyse_payload())

    assert response.status_code == 200
    assert response.json() == mocked
    assert "sk-test-secret-123" not in response.text
    kwargs = run_mock.await_args.kwargs
    assert kwargs["message"] == "my invoice is wrong"
    assert kwargs["provider"] == "openai"
    assert kwargs["model"] == PROVIDERS["openai"].default_model
    assert kwargs["api_key"] == "sk-test-secret-123"
    assert kwargs["agent"].name == "Ticket dispatcher"


def test_analyse_maps_provider_errors(monkeypatch):
    from unittest.mock import AsyncMock

    from fastapi.testclient import TestClient

    from demo.service import app as app_module

    class AuthenticationError(Exception):
        pass

    class RateLimitError(Exception):
        pass

    client = TestClient(app_module.app)

    monkeypatch.setattr(
        app_module,
        "run_analysis",
        AsyncMock(side_effect=AuthenticationError("bad key sk-test-secret-123")),
    )
    response = client.post("/api/analyse", json=_analyse_payload())
    assert response.status_code == 400
    assert "key" in response.json()["error"].lower()
    assert "sk-test-secret-123" not in response.text

    monkeypatch.setattr(
        app_module, "run_analysis", AsyncMock(side_effect=RateLimitError("429"))
    )
    response = client.post("/api/analyse", json=_analyse_payload())
    assert response.status_code == 429
    assert "sk-test-secret-123" not in response.text

    monkeypatch.setattr(
        app_module,
        "run_analysis",
        AsyncMock(side_effect=RuntimeError("boom sk-test-secret-123")),
    )
    response = client.post("/api/analyse", json=_analyse_payload())
    assert response.status_code == 502
    assert "sk-test-secret-123" not in response.text


def test_analyse_maps_wrapped_provider_error(monkeypatch):
    from unittest.mock import AsyncMock

    from fastapi.testclient import TestClient

    from conntrail.contrast import ContrastGenerationError
    from demo.service import app as app_module

    class AuthenticationError(Exception):
        pass

    wrapped = None
    try:
        try:
            raise AuthenticationError("bad key")
        except AuthenticationError as inner:
            raise ContrastGenerationError("LLM call failed") from inner
    except ContrastGenerationError as exc:
        wrapped = exc

    monkeypatch.setattr(app_module, "run_analysis", AsyncMock(side_effect=wrapped))
    client = TestClient(app_module.app)
    response = client.post("/api/analyse", json=_analyse_payload())
    assert response.status_code == 400
    assert "key" in response.json()["error"].lower()
    assert "sk-test-secret-123" not in response.text


def test_analyse_maps_wrapped_rate_limit_to_429(monkeypatch):
    from unittest.mock import AsyncMock

    from fastapi.testclient import TestClient

    from conntrail.analyser import RetryExhaustedError
    from demo.service import app as app_module

    class RateLimitError(Exception):
        pass

    wrapped = RetryExhaustedError(RateLimitError("slow down"))
    monkeypatch.setattr(app_module, "run_analysis", AsyncMock(side_effect=wrapped))
    response = TestClient(app_module.app).post("/api/analyse", json=_analyse_payload())
    assert response.status_code == 429
    assert "sk-test-secret-123" not in response.text


def test_analyse_times_out_clearly(monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock

    from fastapi.testclient import TestClient

    from demo.service import app as app_module

    async def slow(**kwargs):
        await asyncio.sleep(0.2)
        return {}

    monkeypatch.setattr(app_module, "ANALYSIS_TIMEOUT_S", 0.01)
    monkeypatch.setattr(app_module, "run_analysis", AsyncMock(side_effect=slow))
    response = TestClient(app_module.app).post("/api/analyse", json=_analyse_payload())
    assert response.status_code == 504
    assert "timed out" in response.json()["error"].lower()
    assert "sk-test-secret-123" not in response.text


def test_config_lists_providers_and_byok():
    from fastapi.testclient import TestClient

    from demo.service.app import app

    client = TestClient(app)
    body = client.get("/api/config").json()

    assert body["byok"] is True
    assert body["max_message_chars"] == 600
    assert [p["id"] for p in body["providers"]] == [
        "anthropic",
        "openai",
        "groq",
        "openrouter",
        "google",
    ]
    assert all(p["get_key_url"].startswith("https://") for p in body["providers"])


def test_healthz_ok():
    from fastapi.testclient import TestClient

    from demo.service.app import app

    response = TestClient(app).get("/healthz")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_run_analysis_returns_agent_fields(monkeypatch):
    import asyncio

    from conntrail.analyser import AnalysisResult
    from conntrail.contrast import ContrastSet
    from demo.service import runner
    from demo.service.runner import run_analysis

    monkeypatch.setattr(runner, "build_chat_model", lambda *a, **k: object())

    class FakeGenerator:
        last_usage = None
        last_model = "gpt-4o-mini"

        def __init__(self, llm):
            self.llm = llm

        async def generate(self, text):
            return ContrastSet(similar="a", neutral="b", opposite="c")

    class FakeAnalyser:
        async def analyse(self, node_fn, state, contrasts, **kwargs):
            return AnalysisResult(
                original_route="billing",
                contrast_routes={"similar": "billing", "neutral": "technical", "opposite": "technical"},
                entropy_score=0.75,
                attribution_dimension="semantic intensity",
                counterfactual_route="technical",
                raw_outputs={},
            )

    monkeypatch.setattr(runner, "ContrastGenerator", FakeGenerator)
    monkeypatch.setattr(runner, "DivergenceAnalyser", FakeAnalyser)

    payload = asyncio.run(
        run_analysis(
            "my invoice is wrong",
            provider="openai",
            model="gpt-4o-mini",
            api_key="sk-test-secret-123",
            agent=_billing_blueprint(),
        )
    )

    assert payload["agent_name"] == "Ticket dispatcher"
    assert payload["candidate_routes"] == ["billing", "technical"]
    assert payload["provider"] == "openai"
    assert payload["model"] == "gpt-4o-mini"
    assert payload["node_id"] == "ticket_dispatcher"
    assert payload["entropy_score"] == 0.75
    assert payload["stability"] == "fragile"
    assert "ticket_dispatcher" in payload["plain_language_summary"]


def test_run_analysis_invalid_route_reply_yields_unknown_payload(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from conntrail.contrast import ContrastSet
    from demo.service import runner
    from demo.service.runner import run_analysis

    class FakeLLM:
        async def ainvoke(self, messages):
            return SimpleNamespace(content="I cannot choose", usage_metadata=None, response_metadata={})

    class FakeGenerator:
        last_usage = None
        last_model = "gpt-4o-mini"

        def __init__(self, llm):
            self.llm = llm

        async def generate(self, text):
            return ContrastSet(similar="a", neutral="b", opposite="c")

    monkeypatch.setattr(runner, "build_chat_model", lambda *a, **k: FakeLLM())
    monkeypatch.setattr(runner, "ContrastGenerator", FakeGenerator)

    payload = asyncio.run(
        run_analysis(
            "my invoice is wrong",
            provider="openai",
            model="gpt-4o-mini",
            api_key="sk-test-secret-123",
            agent=_billing_blueprint(),
        )
    )

    assert payload["original_route"] == "unknown"
    assert payload["raw_outputs"] == {
        "similar": "unknown",
        "neutral": "unknown",
        "opposite": "unknown",
    }
    assert payload["entropy_score"] == 0.0
    assert payload["agent_name"] == "Ticket dispatcher"
    assert payload["candidate_routes"] == ["billing", "technical"]
    assert payload["trace_id"]
    assert "analysis_overhead" in payload
