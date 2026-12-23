"""Tests for the DSPy-native GEPA LM construction helpers."""
from __future__ import annotations

import pytest

pytest.importorskip("dspy")

from conntrail.utils import providers  # noqa: E402
from examples.gepa.run_live import make_lm  # noqa: E402


def test_openrouter_lm_uses_native_engine_with_native_reasoning_option(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    lm = make_lm("openrouter/deepseek/deepseek-v4.1-flash", max_tokens=128)
    assert lm.engine == "lm15"
    assert "extra_body" not in lm.kwargs
    assert lm.kwargs.get("reasoning_effort") == "none"
    assert lm.model == "openrouter/deepseek/deepseek-v4.1-flash"


def test_anthropic_lm_uses_native_engine(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    lm = make_lm("claude-haiku-4-5-20251001", max_tokens=128)
    assert lm.engine == "lm15"
    assert lm.model == "anthropic/claude-haiku-4-5-20251001"


def test_local_lm_is_chat_mode_and_jwt_disables_thinking_natively(monkeypatch):
    monkeypatch.setattr(providers, "_LOCAL_AUTH_MODE", "jwt")
    monkeypatch.setattr(providers, "_get_local_token", lambda: "tok")
    kwargs = providers.local_chat_kwargs()
    assert kwargs == {"model_type": "chat", "reasoning_effort": "none"}

    lm = make_lm("local/test-model", max_tokens=128)
    assert lm.engine == "lm15"
    assert lm.model == "openai/test-model"
    assert lm.model_type == "chat"
    assert lm.kwargs.get("reasoning_effort") == "none"
    assert "extra_body" not in lm.kwargs


def test_local_lm_without_jwt_uses_chat_mode(monkeypatch):
    monkeypatch.setattr(providers, "_LOCAL_AUTH_MODE", "none")
    assert providers.local_chat_kwargs() == {"model_type": "chat"}
    lm = make_lm("local/test-model", max_tokens=128)
    assert lm.engine == "lm15"
    assert lm.model_type == "chat"
    assert "reasoning_effort" not in lm.kwargs


def test_openrouter_missing_key_raises_runtime_error(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        make_lm("openrouter/deepseek/deepseek-v4.1-flash", max_tokens=128)


def test_anthropic_missing_key_raises_runtime_error(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        make_lm("claude-haiku-4-5-20251001", max_tokens=128)


def test_make_lm_never_imports_litellm(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name == "litellm" or name.startswith("litellm."):
            raise AssertionError(f"litellm import attempted: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(providers, "_LOCAL_AUTH_MODE", "none")
    monkeypatch.setattr(builtins, "__import__", guarded)

    openrouter = make_lm("openrouter/deepseek/deepseek-v4.1-flash", max_tokens=128)
    anthropic = make_lm("claude-haiku-4-5-20251001", max_tokens=128)
    local = make_lm("local/test-model", max_tokens=128)
    assert openrouter.engine == "lm15"
    assert anthropic.engine == "lm15"
    assert local.engine == "lm15"
