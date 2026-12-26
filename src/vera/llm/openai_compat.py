"""OpenAI-compatible chat endpoint (OpenAI, Azure-style proxies, vLLM, Ollama, LM Studio, llama.cpp server ...).

Uses only the standard library, so no extra dependency is needed.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Optional

from .base import LLM, Completion, Messages


class OpenAICompatibleLLM(LLM):
    """``OpenAICompatibleLLM(model="gpt-4o-mini")`` or ``OpenAICompatibleLLM("qwen2.5:7b", base_url="http://localhost:11434/v1")``.

    The API key is read from ``api_key`` or the ``OPENAI_API_KEY`` environment variable (not needed for most
    local servers). Decoding is greedy (temperature 0) with a fixed seed where the server supports it.
    """

    def __init__(self, model: str, base_url: Optional[str] = None, api_key: Optional[str] = None, seed: int = 0,
                 timeout: float = 120.0, extra: Optional[dict] = None):
        self.model, self.name = model, model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.seed, self.timeout, self.extra = seed, timeout, dict(extra or {})

    def _complete(self, messages: Messages, max_tokens: int) -> Completion:
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.0,
                "seed": self.seed, **self.extra}
        req = urllib.request.Request(self.base_url + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json",
                                              **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                r = json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"{self.base_url} returned HTTP {e.code}: {e.read().decode(errors='replace')[:500]}") from e
        u = r.get("usage") or {}
        return Completion(text=r["choices"][0]["message"]["content"] or "", prompt_tokens=u.get("prompt_tokens", 0),
                          completion_tokens=u.get("completion_tokens", 0), model=r.get("model", self.model))
