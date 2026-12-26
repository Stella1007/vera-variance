#!/usr/bin/env bash
# Download the open-weight LLMs (4-bit GGUF, Q4_K_M) used in the paper into models/.
#   qwen1.5b.gguf  main backbone          Qwen/Qwen2.5-1.5B-Instruct-GGUF        (1.12 GB)
#   qwen7b.gguf    follow-up questions    bartowski/Qwen2.5-7B-Instruct-GGUF     (4.68 GB)
#   qwen0.5b.gguf  backbone comparison    Qwen/Qwen2.5-0.5B-Instruct-GGUF        (0.49 GB)
# Run from the repository root. Set VERA_MODELS to use another folder.
set -euo pipefail
M="${VERA_MODELS:-$(pwd)/models}"
mkdir -p "$M"
get() { [ -f "$M/$1" ] || curl -L -o "$M/$1" "$2"; }
get qwen1.5b.gguf "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf"
get qwen7b.gguf   "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf"
get qwen0.5b.gguf "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf"
ls -l "$M"
