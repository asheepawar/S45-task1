"""Ollama (Gemma3) client with JSON extraction and retry-friendly fallbacks."""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict

import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "gemma3"


def call_ollama(prompt: str, model: str = MODEL, temperature: float = 0.0) -> str:
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature},
        },
        timeout=300,
    )
    response.raise_for_status()
    data = response.json()
    return data.get("response", "").strip()


def extract_json_object(text: str) -> Dict[str, Any] | None:
    """Parse first JSON object from model output (handles markdown fences)."""
    raw = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw, re.IGNORECASE)
    if fence:
        raw = fence.group(1).strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    blob = raw[start : end + 1]
    try:
        return json.loads(blob)
    except json.JSONDecodeError:
        return None


def call_llm(prompt: str, model: str = MODEL) -> str:
    """Plain-text completion (backward compatible)."""
    return call_ollama(prompt, model=model)


def call_llm_json(
    prompt: str,
    *,
    model: str = MODEL,
    max_retries: int = 2,
    simplified_prompt_builder: Callable[[int], str] | None = None,
) -> Dict[str, Any]:
    """
    Call Ollama and return a dict. Retries with optional simplified prompt on malformed JSON.
    """
    last_raw = ""
    for attempt in range(max_retries + 1):
        p = prompt
        if attempt > 0 and simplified_prompt_builder:
            p = simplified_prompt_builder(attempt)
        last_raw = call_ollama(p, model=model)
        parsed = extract_json_object(last_raw)
        if parsed is not None:
            return parsed
    return {"_raw_model_output": last_raw, "_parse_error": True}
