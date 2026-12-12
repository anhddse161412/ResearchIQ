from __future__ import annotations

import httpx


class OllamaLLMClient:
    """LLM adapter that implements ResearchIQ's LLMClient protocol."""

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_seconds: int = 120,
        temperature: float = 0.1,
        num_ctx: int = 4096,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
        self.num_ctx = num_ctx

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
            },
        }
        try:
            response = httpx.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise RuntimeError(
                "Could not communicate with Ollama. "
                "Check that Ollama is running and the model is available."
            ) from exc

        data = response.json()
        content = data.get("message", {}).get("content", "")
        if not content.strip():
            raise RuntimeError("Ollama returned an empty response.")
        return content.strip()
