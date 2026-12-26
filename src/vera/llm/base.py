"""LLM backend interface.

VERA needs one operation from a language model: a chat completion with greedy decoding. Any object with a
``chat(messages, max_tokens) -> Completion`` method can be used, so new providers take a few lines
(see :class:`CallableLLM`).
"""
from __future__ import annotations

import abc
import dataclasses
import time
from typing import Callable, Dict, List, Optional

Messages = List[Dict[str, str]]


@dataclasses.dataclass
class Completion:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    model: str = ""


class LLM(abc.ABC):
    """Base class of chat backends. Subclasses implement :meth:`_complete`."""

    name: str = "llm"

    def chat(self, messages: Messages, max_tokens: int = 200) -> Completion:
        t0 = time.time()
        c = self._complete(messages, max_tokens)
        c.seconds = c.seconds or time.time() - t0
        c.model = c.model or self.name
        return c

    @abc.abstractmethod
    def _complete(self, messages: Messages, max_tokens: int) -> Completion:
        ...

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name!r})"


class CallableLLM(LLM):
    """Wrap any function ``f(messages, max_tokens) -> str`` (or ``-> Completion``) as a backend."""

    def __init__(self, fn: Callable, name: str = "callable"):
        self.fn, self.name = fn, name

    def _complete(self, messages: Messages, max_tokens: int) -> Completion:
        out = self.fn(messages, max_tokens)
        return out if isinstance(out, Completion) else Completion(text=str(out))


class ScriptedLLM(LLM):
    """Returns pre-written answers in turn (tests, demos and offline evaluation of stored outputs)."""

    def __init__(self, answers, name: str = "scripted"):
        self.answers, self.name, self.calls = list(answers), name, []

    def _complete(self, messages: Messages, max_tokens: int) -> Completion:
        self.calls.append(messages)
        if not self.answers:
            raise RuntimeError("ScriptedLLM has no answers left")
        return Completion(text=self.answers.pop(0))


def get_llm(spec: Optional[str], **kw) -> Optional[LLM]:
    """Create a backend from a short spec string.

    ``None`` / ``"none"`` / ``"template"``          no LLM (deterministic template rendering)
    ``"llama-cpp:/path/model.gguf"``               local GGUF model through llama-cpp-python
    ``"openai:MODEL"``                             OpenAI API (key in OPENAI_API_KEY)
    ``"openai:MODEL@http://host:port/v1"``         any OpenAI-compatible server (vLLM, Ollama, LM Studio, ...)
    """
    if spec is None or spec.lower() in ("none", "template", ""):
        return None
    kind, _, rest = spec.partition(":")
    kind = kind.lower()
    if kind in ("llama-cpp", "llamacpp", "gguf"):
        from .llama_cpp import LlamaCppLLM
        return LlamaCppLLM(rest, **kw)
    if kind in ("openai", "oai"):
        from .openai_compat import OpenAICompatibleLLM
        model, _, url = rest.partition("@")
        return OpenAICompatibleLLM(model=model, base_url=url or None, **kw)
    raise ValueError(f"unknown LLM spec {spec!r}; use llama-cpp:PATH, openai:MODEL or openai:MODEL@URL")
