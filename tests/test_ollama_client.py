from unittest.mock import MagicMock, patch

import httpx
import pytest

from researchiq.llm.ollama_client import OllamaLLMClient


def test_ollama_client_returns_stripped_content() -> None:
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "message": {"content": "  Grounded answer [Source 1].  "}
    }
    mock_resp.raise_for_status.return_value = None

    with patch("researchiq.llm.ollama_client.httpx.post", return_value=mock_resp) as post:
        client = OllamaLLMClient("http://localhost:11434/", "qwen2.5:3b")
        out = client.generate("sys", "usr")

    assert out == "Grounded answer [Source 1]."
    assert post.call_args.args[0] == "http://localhost:11434/api/chat"


def test_ollama_client_raises_on_empty_response() -> None:
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"message": {"content": "   "}}
    mock_resp.raise_for_status.return_value = None

    with patch("researchiq.llm.ollama_client.httpx.post", return_value=mock_resp):
        client = OllamaLLMClient("http://localhost:11434", "qwen2.5:3b")
        with pytest.raises(RuntimeError, match="empty response"):
            client.generate("sys", "usr")


def test_ollama_client_wraps_http_errors() -> None:
    with patch(
        "researchiq.llm.ollama_client.httpx.post",
        side_effect=httpx.ConnectError("connection refused"),
    ):
        client = OllamaLLMClient("http://localhost:11434", "qwen2.5:3b")
        with pytest.raises(RuntimeError, match="Could not communicate with Ollama"):
            client.generate("sys", "usr")
