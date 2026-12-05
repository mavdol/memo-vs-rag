#!/usr/bin/env bash
# Download the NarrativeQA subset used by the MeMo paper into data/raw/narrativeqa/ and
# verify checksums. Then build data/narrativeqa/ with:
#   cargo run --release -p corpus --bin narrativeqa
#
# - Questions: MeMo's 293 questions over 10 NarrativeQA documents, 2 reference answers each
#   (huggingface.co/datasets/Glow-AI/MeMo, corpus_documents/narrativeqa/).
# - Passages: HippoRAG 2's split of the same 10 documents into 4,111 passages (sentence
#   boundaries, 19–193 words, no overlap). The MeMo paper's NarrativeQA RAG baselines search
#   this exact file (baselines/scripts/run_*_nqa_qwen_seeds.sh in github.com/arunv3rma/MeMo).
# - MeMo's own 75 chunks of the same documents, the text its memory is trained on; only used
#   by scripts/check_narrativeqa_coverage.py (same text as the passages?).
# The documents are Project Gutenberg books and film scripts from IMSDb; the scripts are not
# ours to redistribute, so the passage text stays out of the repository.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/data/raw/narrativeqa"
SUMS="$ROOT/scripts/narrativeqa.sha256"
MEMO=https://huggingface.co/datasets/Glow-AI/MeMo/resolve/e1f4b454d040fab7990943ad441b1d7f536dacd0
HIPPORAG=https://huggingface.co/datasets/osunlp/HippoRAG_2/resolve/5ec05b38deecc3318bb432c69865959c56058990

mkdir -p "$DEST"
fetch() {  # url file
  [[ -f "$DEST/$2" ]] && return
  curl -fsSL --retry 3 -o "$DEST/$2.part" "$1/$2" && mv "$DEST/$2.part" "$DEST/$2"
}
fetch "$MEMO/corpus_documents/narrativeqa" narrativeqa_valid_questions_chunks.jsonl
fetch "$MEMO/corpus_documents/narrativeqa" narrativeqa_valid_corpus_chunks.jsonl
fetch "$HIPPORAG" narrativeqa_dev_10_doc_corpus.json

# macOS ships shasum; most Linux distributions ship sha256sum.
if command -v sha256sum >/dev/null; then SHA=(sha256sum); else SHA=(shasum -a 256); fi
(cd "$DEST" && "${SHA[@]}" -c "$SUMS")
