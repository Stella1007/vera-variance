"""Explain a variance with different LLM backends. Uncomment the backend you have."""
import vera
from vera.demo import demo_expense

scope = demo_expense().scope(unit="Libraries", period="2024")

# 1. Local GGUF model (pip install -e ".[llama]"; bash experiments/download_models.sh)
# engine = vera.VERA(llm="llama-cpp:models/qwen1.5b.gguf")

# 2. OpenAI (export OPENAI_API_KEY=...)
# engine = vera.VERA(llm="openai:gpt-4o-mini")

# 3. Any OpenAI-compatible server: Ollama, vLLM, LM Studio, llama.cpp server
# engine = vera.VERA(llm="openai:qwen2.5:7b@http://localhost:11434/v1")

# 4. Your own function: here a deliberately sloppy "model" that states a wrong direction, a wrong amount and an
#    invented supplier, to show what the verifier does
def sloppy_model(messages, max_tokens):
    return ("Libraries spent $476,457 against a budget of $530,100, so the variance of -$53,643 is unfavorable [E0]. "
            "The end of the Archive Consulting engagement saved $70,000 [E1][T1]. "
            "Metro Office Supply was paid twice for one invoice, which added $39,514 [E2][T6]. "
            "Acme Print also charged $1,250,000 for printing.")


engine = vera.VERA(llm=vera.CallableLLM(sloppy_model, name="sloppy-model"))
result = engine.explain(scope)
print("Model output:\n" + result.raw)
print("\nVerified explanation:\n" + result.text)
print("\nVerifier:", {k: v for k, v in result.verification.items() if k in ("claims_supported", "repairs", "completions", "removed")})
