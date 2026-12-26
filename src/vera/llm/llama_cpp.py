"""Local GGUF models through llama-cpp-python (CPU or GPU), with the settings used in the paper."""
from __future__ import annotations

import os

from .base import LLM, Completion, Messages


class LlamaCppLLM(LLM):
    """``LlamaCppLLM("models/qwen1.5b.gguf")``; greedy decoding with a fixed seed, as in the paper."""

    def __init__(self, model_path: str, n_ctx: int = 4096, n_threads: int = None, seed: int = 0, **llama_kw):
        try:
            from llama_cpp import Llama
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError("install the llama extra: pip install 'vera-variance[llama]'") from e
        if not os.path.exists(model_path):
            raise FileNotFoundError(model_path)
        self.seed = seed
        self.name = os.path.basename(model_path).replace(".gguf", "")
        self.model = Llama(model_path=model_path, n_ctx=n_ctx, seed=seed, verbose=False,
                           n_threads=n_threads or int(os.environ.get("NTHREADS", "2")), **llama_kw)

    def _complete(self, messages: Messages, max_tokens: int) -> Completion:
        r = self.model.create_chat_completion(messages=messages, max_tokens=max_tokens, temperature=0.0, seed=self.seed)
        u = r.get("usage", {})
        return Completion(text=r["choices"][0]["message"]["content"], prompt_tokens=u.get("prompt_tokens", 0),
                          completion_tokens=u.get("completion_tokens", 0))

    def create_chat_completion(self, **kw):
        """Direct access to llama.cpp (used by the VA-NSF baseline for grammar-constrained decoding)."""
        return self.model.create_chat_completion(**kw)
