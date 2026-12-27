"""Resilient Ollama embedding client with timeouts, retries, and task prefixes."""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from typing import Sequence

logger = logging.getLogger(__name__)


class OllamaError(RuntimeError):
    """Raised when Ollama is unreachable or returns an invalid payload."""


def _post_json(url: str, payload: dict, timeout: int, retries: int = 2) -> dict:
    body = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.load(resp)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = exc
            if attempt < retries:
                backoff = 1.5 * (attempt + 1)
                logger.warning("Ollama request failed (%s). Retrying in %.1fs...", exc, backoff)
                time.sleep(backoff)
    raise OllamaError(f"Failed calling Ollama at {url}: {last_err}") from last_err


def list_models(base_url: str, timeout: int = 10) -> list[str]:
    """Return names of locally pulled Ollama models."""
    url = f"{base_url}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = json.load(resp)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise OllamaError(f"Ollama server not reachable at {url}: {exc}") from exc
    return [m.get("name", "") for m in data.get("models", [])]


def _prefix_for_model(model: str, kind: str) -> str:
    """Apply nomic-embed-text asymmetric task prefixes when applicable."""
    if "nomic-embed" in model.lower():
        return "search_document: " if kind == "document" else "search_query: "
    return ""


def embed_texts(
    texts: Sequence[str],
    *,
    base_url: str,
    model: str,
    kind: str = "document",
    timeout: int = 120,
) -> list[list[float]]:
    """Embed a batch of documents or queries via Ollama /api/embed."""
    if not texts:
        return []
    if kind not in {"document", "query"}:
        raise ValueError(f"kind must be 'document' or 'query', got {kind!r}")
    prefix = _prefix_for_model(model, kind)
    payload = {
        "model": model,
        "input": [prefix + t for t in texts],
    }
    data = _post_json(f"{base_url}/api/embed", payload, timeout=timeout)
    embeddings = data.get("embeddings")
    if not isinstance(embeddings, list) or len(embeddings) != len(texts):
        raise OllamaError(
            f"Unexpected embeddings response from {model}: expected {len(texts)} vectors."
        )
    return embeddings


def embed_query(
    question: str,
    *,
    base_url: str,
    model: str,
    timeout: int = 60,
) -> list[float]:
    """Embed a single user question with the query prefix."""
    cleaned = question.strip()
    if not cleaned:
        raise ValueError("Question cannot be empty.")
    return embed_texts(
        [cleaned],
        base_url=base_url,
        model=model,
        kind="query",
        timeout=timeout,
    )[0]
