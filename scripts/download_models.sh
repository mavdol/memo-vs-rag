#!/usr/bin/env bash
# Download the local retrieval models (GGUF, for llama.cpp) into models/, pinned by revision.
# Needs the Hugging Face CLI: pip install -U huggingface_hub  (provides `hf`).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# Qwen3-Embedding-0.6B, official GGUF from Qwen. f16 = closest to the original weights
# (checked against them by scripts/check_embedding_fidelity.py).
hf download Qwen/Qwen3-Embedding-0.6B-GGUF Qwen3-Embedding-0.6B-f16.gguf \
  --revision 370f27d7550e0def9b39c1f16d3fbaa13aa67728 \
  --local-dir models/qwen3-embedding-0.6b

ls -lh models/*/*.gguf
