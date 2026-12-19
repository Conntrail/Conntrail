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
