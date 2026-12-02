#!/usr/bin/env bash
# Download MuSiQue v1.0 into data/raw/musique/ and verify checksums.
# Source: https://github.com/stonybrooknlp/musique (CC BY 4.0), file id from its download_data.sh.
# Upstream script uses `gdown --id`, which recent gdown removed; we pass the id positionally.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/data/raw/musique"
SUMS="$ROOT/scripts/musique_v1.0.sha256"
GDRIVE_ID="1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h"

if [[ -f "$DEST/musique_ans_v1.0_dev.jsonl" ]]; then
  echo "Already present, verifying: $DEST"
else
  command -v gdown >/dev/null || { echo "gdown not found: pip install gdown (inside a venv)"; exit 1; }
  TMP="$(mktemp -d)"
  trap 'rm -rf "$TMP"' EXIT
  gdown "$GDRIVE_ID" -O "$TMP/musique_v1.0.zip"
  unzip -q "$TMP/musique_v1.0.zip" -d "$TMP"
  mkdir -p "$DEST"
  mv "$TMP"/data/*.json "$TMP"/data/*.jsonl "$DEST"/
fi

# macOS ships shasum; most Linux distributions ship sha256sum.
if command -v sha256sum >/dev/null; then SHA=(sha256sum); else SHA=(shasum -a 256); fi
(cd "$DEST" && "${SHA[@]}" -c "$SUMS")
