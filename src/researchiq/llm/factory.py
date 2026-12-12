from __future__ import annotations

from researchiq.config import Settings
from researchiq.llm.ollama_client import OllamaLLMClient
from researchiq.llm.providers import (
    FallbackLLMClient,
    GeminiLLMClient,
    OpenAICompatibleLLMClient,
)
from researchiq.rag.engine import LLMClient


def _build_single_provider(name: str, settings: Settings) -> LLMClient | None:
    provider = name.strip().lower()
    if provider == "ollama":
        if not settings.ollama_model:
            return None
        return OllamaLLMClient(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            timeout_seconds=settings.ollama_timeout_seconds,
            temperature=settings.llm_temperature,
            num_ctx=settings.llm_num_ctx,
        )
    if provider == "openai":
        if not settings.openai_api_key:
            return None
        return OpenAICompatibleLLMClient(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            base_url=settings.openai_base_url,
            temperature=settings.llm_temperature,
        )
    if provider == "gemini":
        if not settings.gemini_api_key:
            return None
        return GeminiLLMClient(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            temperature=settings.llm_temperature,
        )
    raise ValueError(f"Unsupported LLM provider: {name}")


def build_llm_client(settings: Settings) -> LLMClient | None:
    """Build primary + fallback LLMClient chain from Settings."""
    ordered_names = [settings.llm_provider]
    if settings.llm_fallback_providers:
        ordered_names.extend(
            p.strip()
            for p in settings.llm_fallback_providers.split(",")
            if p.strip()
        )

    clients: list[LLMClient] = []
    seen: set[str] = set()
    for name in ordered_names:
        key = name.strip().lower()
        if key in seen:
            continue
        seen.add(key)
        client = _build_single_provider(key, settings)
        if client is not None:
            clients.append(client)

    if not clients:
        return None
    if len(clients) == 1:
        return clients[0]
    return FallbackLLMClient(clients)
