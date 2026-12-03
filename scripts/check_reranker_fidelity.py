# /// script
# requires-python = ">=3.11"
# dependencies = ["sentence-transformers>=3", "torch>=2.4", "scipy>=1.11"]
# ///
"""Check that the llama.cpp reranker server reproduces the original bge-reranker-v2-m3.

    scripts/serve_reranker.sh          # in another terminal
    uv run scripts/check_reranker_fidelity.py

The tuned RAG reorders its candidates with the GGUF conversion of BAAI's cross-encoder,
served by llama.cpp. We compare its scores with the reference implementation
(sentence-transformers CrossEncoder, original weights) on real questions and passages:
  1. the raw scores (logits) should agree: Pearson ≥ 0.999 overall;
  2. per question, the ranking should agree: Spearman ≥ 0.98, same top-5.

Candidates per question: its supporting paragraphs, its hard negatives (distractors chosen
to be close to the question) and random paragraphs, formatted "title\\ntext" as the RAG does.

Memory safety (8 GB Macs): the reference model runs on the CPU, never on the GPU (MPS).
GPU memory is wired (cannot be swapped); PyTorch on MPS next to a llama.cpp server once
froze an 8 GB Mac until the hardware watchdog rebooted it. Reference scores are cached in
models/fidelity/, so re-running the check does not load PyTorch again.
"""

import hashlib
import json
import os
import random
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from sentence_transformers import CrossEncoder

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = "BAAI/bge-reranker-v2-m3"
REFERENCE_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
SERVER = os.environ.get("RERANKER_BASE_URL", "http://127.0.0.1:8084/v1")
N_QUESTIONS, N_CANDIDATES, TOP_K = 20, 20, 5


def served(query: str, docs: list[str]) -> np.ndarray:
    body = json.dumps({"model": REFERENCE, "query": query, "documents": docs}).encode()
    req = urllib.request.Request(f"{SERVER}/rerank", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        results = json.load(r)["results"]
    scores = np.empty(len(docs))
    for item in results:
        scores[item["index"]] = item["relevance_score"]
    return scores


def reference_scores(pairs: list[tuple[str, str]]) -> np.ndarray:
    """Scores from the original model on the CPU, cached by inputs + model revision."""
    key = hashlib.sha256(json.dumps([REFERENCE_REVISION, pairs]).encode()).hexdigest()[:16]
    cache = ROOT / "models" / "fidelity" / f"reranker-{key}.npy"
    if cache.exists():
        return np.load(cache)
    # Identity activation: raw logits, as the server returns them.
    model = CrossEncoder(REFERENCE, revision=REFERENCE_REVISION, device="cpu", activation_fn=torch.nn.Identity())
    scores = np.asarray(model.predict(pairs, batch_size=8), dtype=float)
    del model
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, scores)
    return scores


def load_sample():
    corpus = {p["id"]: p for p in map(json.loads, (ROOT / "data/corpus.jsonl").open())}
    questions = [json.loads(line) for line in (ROOT / "data/questions.jsonl").open()]
    rng = random.Random(0)
    memory = sorted(p for p, row in corpus.items() if row["in_memory"])
    sample = []
    for q in rng.sample(questions, N_QUESTIONS):
        ids = list(dict.fromkeys(q["supporting"] + q["negatives"]))
        ids += rng.sample([p for p in memory if p not in ids], N_CANDIDATES - len(ids))
        sample.append((q, [f"{corpus[i]['title']}\n{corpus[i]['text']}" for i in ids]))
    return sample


def main() -> int:
    sample = load_sample()
    print(f"{len(sample)} questions × {N_CANDIDATES} candidates; server {SERVER}")
    pairs = [(q["question"], d) for q, docs in sample for d in docs]
    ref = reference_scores(pairs).reshape(len(sample), N_CANDIDATES)  # first: no server needed
    try:
        urllib.request.urlopen(SERVER.removesuffix("/v1") + "/health", timeout=5)
    except OSError:
        print("reference scores cached; start scripts/serve_reranker.sh and re-run to compare")
        return 2

    all_a, all_b, rhos, same_top = [], [], [], []
    for (q, docs), b in zip(sample, ref):
        a = served(q["question"], docs)
        all_a += list(a)
        all_b += list(b)
        rhos.append(spearmanr(a, b).statistic)
        same_top.append(set(np.argsort(-a)[:TOP_K]) == set(np.argsort(-b)[:TOP_K]))

    r = pearsonr(all_a, all_b).statistic
    diff = np.abs(np.array(all_a) - np.array(all_b))
    checks = {
        f"Pearson(scores) = {r:.4f}  (≥ 0.999)": r >= 0.999,
        f"Spearman per question: min {min(rhos):.3f}, mean {np.mean(rhos):.3f}  (min ≥ 0.98)": min(rhos) >= 0.98,
        f"same top-{TOP_K}: {np.mean(same_top):.0%} of questions  (≥ 90 %)": np.mean(same_top) >= 0.9,
    }
    print(f"score difference |llama.cpp − reference|: mean {diff.mean():.3f}, max {diff.max():.3f}")
    for text, ok in checks.items():
        print(f"{text:70} {'ok' if ok else 'FAIL'}")
    passed = all(checks.values())
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
