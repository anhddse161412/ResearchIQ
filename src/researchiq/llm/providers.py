from __future__ import annotations

import logging
from typing import Sequence

import httpx

from researchiq.rag.engine import LLMClient

logger = logging.getLogger("researchiq.llm")


class OpenAICompatibleLLMClient:
    """Adapter for OpenAI and OpenAI-compatible chat completion APIs."""

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: int = 60,
        temperature: float = 0.1,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            response = httpx.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"OpenAI-compatible API call failed for model '{self.model}'."
            ) from exc

        data = response.json()
        choices = data.get("choices") or []
        content = (
            choices[0].get("message", {}).get("content", "")
            if choices
            else ""
        )
        if not content.strip():
            raise RuntimeError("OpenAI-compatible API returned an empty response.")
        return content.strip()


class GeminiLLMClient:
    """Adapter for Google Gemini generateContent REST API."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_seconds: int = 60,
        temperature: float = 0.1,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": self.temperature},
        }
        url = f"{self.base_url}/models/{self.model}:generateContent"
        try:
            response = httpx.post(
                url,
                params={"key": self.api_key},
                json=payload,
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"Gemini API call failed for model '{self.model}'."
            ) from exc

        data = response.json()
        candidates = data.get("candidates") or []
        parts = (
            candidates[0].get("content", {}).get("parts", [])
            if candidates
            else []
        )
        content = "".join(p.get("text", "") for p in parts)
        if not content.strip():
            raise RuntimeError("Gemini API returned an empty response.")
        return content.strip()


class FallbackLLMClient:
    """Try primary LLMClient first, falling back sequentially on failure."""

    def __init__(self, clients: Sequence[LLMClient]) -> None:
        if not clients:
            raise ValueError("FallbackLLMClient requires at least one client")
        self.clients = list(clients)

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        errors: list[str] = []
        for client in self.clients:
            try:
                return client.generate(system_prompt, user_prompt)
            except Exception as exc:
                name = type(client).__name__
                logger.warning("LLM provider %s failed: %s", name, exc)
                errors.append(f"{name}: {exc}")

        raise RuntimeError(
            "All configured LLM providers failed: " + " | ".join(errors)
        )
