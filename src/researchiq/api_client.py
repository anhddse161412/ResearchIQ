from __future__ import annotations

from typing import Any

import httpx


def fetch_health(base_url: str, timeout: float = 5.0) -> dict[str, Any]:
    response = httpx.get(f"{base_url.rstrip('/')}/health", timeout=timeout)
    response.raise_for_status()
    return response.json()


def post_search(
    base_url: str,
    query: str,
    top_k: int = 5,
    mode: str = "hybrid",
    timeout: float = 30.0,
) -> dict[str, Any]:
    response = httpx.post(
        f"{base_url.rstrip('/')}/search",
        json={"query": query, "top_k": top_k, "mode": mode},
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()


def post_ask(
    base_url: str,
    question: str,
    top_k: int = 5,
    timeout: float = 120.0,
) -> dict[str, Any]:
    response = httpx.post(
        f"{base_url.rstrip('/')}/ask",
        json={"question": question, "top_k": top_k},
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()


def list_papers(base_url: str, timeout: float = 10.0) -> list[dict[str, Any]]:
    response = httpx.get(f"{base_url.rstrip('/')}/papers", timeout=timeout)
    response.raise_for_status()
    return response.json().get("papers", [])


def post_analyze(
    base_url: str,
    document_id: str,
    timeout: float = 180.0,
) -> dict[str, Any]:
    response = httpx.post(
        f"{base_url.rstrip('/')}/papers/{document_id}/analyze",
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()


def post_compare(
    base_url: str,
    document_ids: list[str],
    timeout: float = 300.0,
) -> dict[str, Any]:
    response = httpx.post(
        f"{base_url.rstrip('/')}/papers/compare",
        json={"document_ids": document_ids},
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()
