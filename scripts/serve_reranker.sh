#!/usr/bin/env bash
# Serve bge-reranker-v2-m3 with llama.cpp (Metal on Apple Silicon):
#   POST http://127.0.0.1:8084/v1/rerank  {"query": …, "documents": [...]}
# Runs in the foreground; stop with Ctrl-C. Model: scripts/download_models.sh.
#
# A cross-encoder: it reads the question and one passage together and returns a relevance
# score, slower but more accurate than comparing two independent embeddings. The tuned RAG
# uses it to reorder the top candidates of the hybrid search.
#
# The GGUF is our own conversion of BAAI's weights (scripts/download_models.sh): it matches
# the original model (scripts/check_reranker_fidelity.py), a ready-made one did not.
#
# Sizing (Mac with 8 GB): a (question, passage) pair is at most ~520 tokens. 4 slots share
# a 2,048-token context; the micro-batch holds any single pair. Footprint ~115 MB (an
# encoder keeps no attention cache).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL="$ROOT/models/bge-reranker-v2-m3-ours/bge-reranker-v2-m3-f16.gguf"
PORT="${RERANKER_PORT:-8084}"

[[ -f "$MODEL" ]] || { echo "missing $MODEL: run scripts/download_models.sh" >&2; exit 1; }

exec llama-server \
  -m "$MODEL" \
  --alias BAAI/bge-reranker-v2-m3 \
  --reranking \
  -c 2048 -np 4 --kv-unified -b 2048 -ub 2048 \
  -ngl 99 \
  --host 127.0.0.1 --port "$PORT"
