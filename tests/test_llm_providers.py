from unittest.mock import MagicMock, patch

import httpx
import pytest

from researchiq.config import Settings
from researchiq.llm.factory import build_llm_client
from researchiq.llm.providers import (
    FallbackLLMClient,
    GeminiLLMClient,
    OpenAICompatibleLLMClient,
)


class FailingLLM:
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        raise RuntimeError("primary down")


class WorkingLLM:
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return "fallback reply"


def test_openai_compatible_client_parses_response() -> None:
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": "  OpenAI answer  "}}]
    }
    mock_resp.raise_for_status.return_value = None

    with patch("researchiq.llm.providers.httpx.post", return_value=mock_resp):
        client = OpenAICompatibleLLMClient(api_key="sk-test", model="gpt-4o-mini")
        assert client.generate("sys", "usr") == "OpenAI answer"


def test_gemini_client_parses_response() -> None:
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": "Gemini "}, {"text": "answer"}]}}]
    }
    mock_resp.raise_for_status.return_value = None

    with patch("researchiq.llm.providers.httpx.post", return_value=mock_resp):
        client = GeminiLLMClient(api_key="gem-key", model="gemini-2.5-flash")
        assert client.generate("sys", "usr") == "Gemini answer"


def test_fallback_client_uses_second_provider_on_failure() -> None:
    fb = FallbackLLMClient([FailingLLM(), WorkingLLM()])
    assert fb.generate("sys", "usr") == "fallback reply"


def test_fallback_client_raises_when_all_fail() -> None:
    fb = FallbackLLMClient([FailingLLM()])
    with pytest.raises(RuntimeError, match="All configured LLM providers failed"):
        fb.generate("sys", "usr")


def test_build_llm_client_creates_fallback_chain() -> None:
    cfg = Settings(
        llm_provider="ollama",
        llm_fallback_providers="gemini,openai",
        ollama_model="qwen2.5:3b",
        gemini_api_key="gem-key",
        openai_api_key="sk-key",
    )
    client = build_llm_client(cfg)
    assert isinstance(client, FallbackLLMClient)
    assert len(client.clients) == 3


def test_openai_client_wraps_http_error() -> None:
    with patch(
        "researchiq.llm.providers.httpx.post",
        side_effect=httpx.ConnectError("boom"),
    ):
        client = OpenAICompatibleLLMClient(api_key="sk-test", model="gpt-4o-mini")
        with pytest.raises(RuntimeError, match="OpenAI-compatible API call failed"):
            client.generate("sys", "usr")
