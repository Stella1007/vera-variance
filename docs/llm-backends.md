# LLM backends

VERA needs one operation from a language model: a chat completion with greedy decoding. Pass a backend, or a spec
string, to `VERA(llm=...)` or to the CLI's `--llm`.

| spec | backend | install |
|---|---|---|
| `None`, `"template"` | no LLM; deterministic rendering of the evidence card | |
| `"llama-cpp:models/qwen1.5b.gguf"` | local GGUF model (llama.cpp) | `pip install -e ".[llama]"` |
| `"openai:gpt-4o-mini"` | OpenAI API; key from `OPENAI_API_KEY` | |
| `"openai:qwen2.5:7b@http://localhost:11434/v1"` | Ollama | |
| `"openai:Qwen/Qwen2.5-7B-Instruct@http://localhost:8000/v1"` | vLLM | |
| `"openai:local-model@http://localhost:1234/v1"` | LM Studio | |

The OpenAI-compatible backend uses only the standard library; set `OPENAI_BASE_URL` to change the default URL.

## Models used in the paper

| file | model | download |
|---|---|---|
| `qwen1.5b.gguf` | Qwen2.5-1.5B-Instruct, Q4_K_M | https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF |
| `qwen7b.gguf` | Qwen2.5-7B-Instruct, Q4_K_M | https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF |
| `qwen0.5b.gguf` | Qwen2.5-0.5B-Instruct, Q4_K_M | https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF |

`bash experiments/download_models.sh` downloads them. `LlamaCppLLM` uses `n_ctx=4096`, greedy decoding and seed 0;
`NTHREADS` sets the number of CPU threads.

## Your own backend

```python
import vera

def my_model(messages, max_tokens):
    ...                                   # call your model; return its reply as a string
    return text

engine = vera.VERA(llm=vera.CallableLLM(my_model, name="my-model"))
```

or subclass `vera.LLM` and implement `_complete(messages, max_tokens) -> vera.llm.Completion`.

`vera.ScriptedLLM([...])` replays fixed answers, which is useful for tests and for re-verifying stored model outputs.

## Model size

In the paper, Qwen2.5-1.5B produced valid explanations for 98.2% of the held-out tasks after verification. Larger
models follow the citation format more closely and need fewer repairs. The checks applied by the verifier are the
same for every model.
