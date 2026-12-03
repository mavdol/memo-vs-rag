# /// script
# requires-python = ">=3.11"
# dependencies = ["sentence-transformers>=3", "torch>=2.4"]
# ///
"""Check that the llama.cpp embedding server reproduces the original Qwen3-Embedding model.

    scripts/serve_embedding.sh          # in another terminal
    uv run scripts/check_embedding_fidelity.py

The retrieval code calls the GGUF model served by llama.cpp. A wrong setting (pooling,
missing end-of-text token, query instruction format) would silently degrade retrieval, so
we compare it with the reference implementation (sentence-transformers, original weights)
on real corpus passages and questions:
  1. cosine(llama.cpp vector, reference vector) for every text: should be ≥ 0.99;
  2. for each question, the top-5 passages under both models: should be the same.

Passages are embedded in both formats used by the index ("title\\ntext" and text only);
questions get the instruction prefix that Qwen3-Embedding expects on queries only.

Memory safety (8 GB Macs): the reference model runs on the CPU, never on the GPU (MPS).
GPU memory is wired (cannot be swapped); PyTorch on MPS next to a llama.cpp server once
froze an 8 GB Mac until the hardware watchdog rebooted it. Reference vectors are cached in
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
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = "Qwen/Qwen3-Embedding-0.6B"
REFERENCE_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
SERVER = os.environ.get("EMBEDDING_BASE_URL", "http://127.0.0.1:8083/v1")
INSTRUCTION = os.environ.get(
    "EMBEDDING_QUERY_INSTRUCTION",
    "Given a multi-hop question, retrieve Wikipedia passages that help answer it",
)
N_QUESTIONS, N_PASSAGES, TOP_K = 20, 80, 5


def query_text(question: str) -> str:
    # Format from the Qwen3-Embedding model card.
    return f"Instruct: {INSTRUCTION}\nQuery:{question}"


def served(texts: list[str]) -> np.ndarray:
    out = []
    for i in range(0, len(texts), 16):
        body = json.dumps({"model": REFERENCE, "input": texts[i : i + 16]}).encode()
        req = urllib.request.Request(f"{SERVER}/embeddings", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as r:
            out += [d["embedding"] for d in sorted(json.load(r)["data"], key=lambda d: d["index"])]
    v = np.array(out, dtype=np.float64)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def reference(texts: dict[str, list[str]]) -> dict[str, np.ndarray]:
    """Vectors from the original model on the CPU, cached by inputs + model revision."""
    key = hashlib.sha256(json.dumps([REFERENCE_REVISION, texts], sort_keys=True).encode()).hexdigest()[:16]
    cache = ROOT / "models" / "fidelity" / f"embedding-{key}.npz"
    if cache.exists():
        return dict(np.load(cache))
    model = SentenceTransformer(REFERENCE, revision=REFERENCE_REVISION, device="cpu")
    out = {}
    for name, items in texts.items():
        v = model.encode(items, batch_size=8).astype(np.float64)
        out[name] = v / np.linalg.norm(v, axis=1, keepdims=True)
    del model
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **out)
    return out


def load_sample():
    corpus = {p["id"]: p for p in map(json.loads, (ROOT / "data/corpus.jsonl").open())}
    questions = [json.loads(line) for line in (ROOT / "data/questions.jsonl").open()]
    rng = random.Random(0)
    qs = rng.sample(questions, N_QUESTIONS)
    ids = {pid for q in qs for pid in q["supporting"]}
    others = sorted(set(p for p, row in corpus.items() if row["in_memory"]) - ids)
    ids |= set(rng.sample(others, max(0, N_PASSAGES - len(ids))))
    return qs, [corpus[i] for i in sorted(ids)]


def main() -> int:
    qs, passages = load_sample()
    texts = {
        "query": [query_text(q["question"]) for q in qs],
        "title+text": [f"{p['title']}\n{p['text']}" for p in passages],
        "text only": [p["text"] for p in passages],
    }
    print(f"{len(qs)} questions, {len(passages)} passages; server {SERVER}")
    ref = reference(texts)  # first: no server needed

    ok = True
    vecs = {}
    for name, items in texts.items():
        a = served(items)
        b = ref[name]
        cos = (a * b).sum(axis=1)
        vecs[name] = (a, b)
        good = cos.min() >= 0.99
        ok &= good
        print(f"cosine {name:10}  min={cos.min():.4f}  mean={cos.mean():.4f}  {'ok' if good else 'TOO LOW'}")

    qa, qb = vecs["query"]
    for fmt in ("title+text", "text only"):
        pa, pb = vecs[fmt]
        top_a = np.argsort(-(qa @ pa.T), axis=1)[:, :TOP_K]
        top_b = np.argsort(-(qb @ pb.T), axis=1)[:, :TOP_K]
        same = np.mean([set(x) == set(y) for x, y in zip(top_a, top_b)])
        overlap = np.mean([len(set(x) & set(y)) / TOP_K for x, y in zip(top_a, top_b)])
        ids = [p["id"] for p in passages]
        recall = lambda top: np.mean(  # noqa: E731
            [len({ids[j] for j in t} & set(q["supporting"])) / len(q["supporting"]) for t, q in zip(top, qs)]
        )
        good = overlap >= 0.95
        ok &= good
        print(
            f"top-{TOP_K} {fmt:10}  identical sets={same:.0%}  overlap={overlap:.0%}  "
            f"recall llama.cpp={recall(top_a):.0%} reference={recall(top_b):.0%}  {'ok' if good else 'DIFFERENT'}"
        )

    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
