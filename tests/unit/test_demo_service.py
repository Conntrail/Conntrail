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
