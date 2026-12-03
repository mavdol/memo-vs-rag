#!/usr/bin/env bash
# Serve Qwen3-Embedding-0.6B with llama.cpp (Metal on Apple Silicon), OpenAI-compatible:
#   POST http://127.0.0.1:8083/v1/embeddings
# Runs in the foreground; stop with Ctrl-C. Model: scripts/download_models.sh.
#
# Settings follow Qwen's model card: last-token pooling (Qwen3-Embedding is a decoder:
# the embedding is the hidden state of the final token) and a micro-batch large enough to
# hold a whole input. The server L2-normalises the output.
#
# Sizing (Mac with 8 GB): the longest passage is 459 tokens (title + text), 132 on average.
# The attention (KV) cache is reserved up front: ~112 KB per token of context for this
# model, so -c sets the memory: 8,192 → ~940 MB, 2,048 → ~230 MB (server footprint ~300 MB;
# the weights are memory-mapped from the GGUF file and not counted). 4 slots share the
# 2,048 tokens (--kv-unified): enough for 4 of the longest passages at once.
# Speed is compute-bound, not set by these flags: ~2,300 tokens/s on an M2 (≈ 9 passages/s
# for the two formats of the index; one question ≈ 10 ms); 16 slots were no faster.
# Qwen's example uses -ub 8192, which only makes the compute buffer larger here.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL="$ROOT/models/qwen3-embedding-0.6b/Qwen3-Embedding-0.6B-f16.gguf"
PORT="${EMBEDDING_PORT:-8083}"

[[ -f "$MODEL" ]] || { echo "missing $MODEL: run scripts/download_models.sh" >&2; exit 1; }

exec llama-server \
  -m "$MODEL" \
  --alias Qwen/Qwen3-Embedding-0.6B \
  --embedding --pooling last \
  -c 2048 -np 4 --kv-unified -b 2048 -ub 2048 \
  -ngl 99 \
  --host 127.0.0.1 --port "$PORT"
