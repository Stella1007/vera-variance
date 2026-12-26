"""Chat backends: local GGUF models (llama.cpp), any OpenAI-compatible server, or your own function."""
from .base import LLM, CallableLLM, Completion, ScriptedLLM, get_llm


def __getattr__(name):  # lazy: optional dependencies load only when a backend is used
    if name == "LlamaCppLLM":
        from .llama_cpp import LlamaCppLLM
        return LlamaCppLLM
    if name == "OpenAICompatibleLLM":
        from .openai_compat import OpenAICompatibleLLM
        return OpenAICompatibleLLM
    raise AttributeError(name)


__all__ = ["LLM", "CallableLLM", "Completion", "ScriptedLLM", "get_llm", "LlamaCppLLM", "OpenAICompatibleLLM"]
