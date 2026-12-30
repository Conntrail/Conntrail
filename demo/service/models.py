"""
Provider registry and explicit-key model builders for the live demo.

The demo is bring-your-own-key only: every request supplies its own provider,
model and API key. No key is read from the server environment and no server
key is stored, cached or logged.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


@dataclass(frozen=True)
class ProviderSpec:
    id: str
    label: str
    default_model: str
    key_prefix: str
    get_key_url: str


PROVIDERS: dict[str, ProviderSpec] = {
    "anthropic": ProviderSpec(
        id="anthropic",
        label="Claude",
        default_model="claude-haiku-4-5-20251001",
        key_prefix="sk-ant-",
        get_key_url="https://console.anthropic.com/settings/keys",
    ),
    "openai": ProviderSpec(
        id="openai",
        label="OpenAI",
        default_model="gpt-4o-mini",
        key_prefix="sk-",
        get_key_url="https://platform.openai.com/api-keys",
    ),
    "groq": ProviderSpec(
        id="groq",
        label="Groq",
        default_model="llama-3.3-70b-versatile",
        key_prefix="gsk_",
        get_key_url="https://console.groq.com/keys",
    ),
    "openrouter": ProviderSpec(
        id="openrouter",
        label="OpenRouter",
        default_model="deepseek/deepseek-v4.1-flash-1214",
        key_prefix="sk-or-",
        get_key_url="https://openrouter.ai/settings/keys",
    ),
    "google": ProviderSpec(
        id="google",
        label="Google Gemini",
        default_model="gemini-2.0-flash",
        key_prefix="AIza",
        get_key_url="https://aistudio.google.com/app/apikey",
    ),
}


def provider_configs() -> list[dict[str, str]]:
    """Serializable provider metadata for GET /api/config."""
    return [asdict(spec) for spec in PROVIDERS.values()]


def build_chat_model(provider: str, model: str, api_key: str, *, max_tokens: int = 1500):
    """Build a LangChain chat model with an explicit API key.

    The key is passed directly to the provider client; this function never
    reads provider keys from environment variables.
    """
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=model,
            api_key=api_key,
            temperature=0.0,
            max_tokens=max_tokens,
        )
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model,
            api_key=api_key,
            temperature=0.0,
            max_tokens=max_tokens,
            stream_usage=True,
        )
    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=model,
            api_key=api_key,
            temperature=0.0,
            max_tokens=max_tokens,
        )
    if provider == "openrouter":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=_OPENROUTER_BASE_URL,
            temperature=0.0,
            max_tokens=max_tokens,
            stream_usage=True,
            # OpenRouter routes some models (e.g. DeepSeek V4.1 Flash) through
            # reasoning by default; without this, small token budgets are spent
            # on hidden reasoning and can return empty content.
            reasoning_effort="none",
        )
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=api_key,
            temperature=0.0,
            max_output_tokens=max_tokens,
        )
    raise ValueError(f"Unknown provider: {provider!r}")
