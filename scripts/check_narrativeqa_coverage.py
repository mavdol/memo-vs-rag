"""Check that RAG's NarrativeQA passages hold the same text as MeMo's training documents.

RAG searches HippoRAG 2's 4,111 passages; MeMo's memory is trained on MeMo's own 75 chunks
of the same 10 documents (both fetched by scripts/download_narrativeqa.sh). If one version
missed part of a document, the two systems would not be reading the same books.

Per document: both texts are lowercased and reduced to letters and digits (the passages are
tokenized, `do n't`, the chunks are not), then every 30-character window, taken every 10
characters, is looked up in the other version. Reports the share found, both ways, and the
longest run of windows not found. MeMo's chunks overlap each other, so their text is longer.

Run: python3 -I scripts/check_narrativeqa_coverage.py
"""

import json
import re
from collections import defaultdict
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data/raw/narrativeqa"
WINDOW, STEP = 30, 10


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", re.sub(r"<[^>]+>", " ", text.lower()))


def windows(s: str) -> set[str]:
    return {s[i : i + WINDOW] for i in range(len(s) - WINDOW + 1)}


def compare(s: str, other: set[str]) -> tuple[float, int]:
    """Share of s's windows found in other; longest run (in characters) not found."""
    found = total = run = longest = 0
    for i in range(0, len(s) - WINDOW + 1, STEP):
        total += 1
        if s[i : i + WINDOW] in other:
            found += 1
            run = 0
        else:
            run += STEP
            longest = max(longest, run)
    return found / total, longest


def main() -> None:
    passages = json.loads((RAW / "narrativeqa_dev_10_doc_corpus.json").read_text())
    rag: dict[str, list[tuple[int, str]]] = defaultdict(list)
    title = {}
    for p in passages:
        doc, pos = p["idx"].rsplit("_", 1)
        rag[doc].append((int(pos), norm(p["text"])))
        title[doc] = p["title"]
    memo: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for line in (
        (RAW / "narrativeqa_valid_corpus_chunks.jsonl").read_text().splitlines()
    ):
        c = json.loads(line)
        doc, pos = c["docid"].rsplit("_chunk", 1)
        memo[doc].append((int(pos), norm(c["text"])))
    assert rag.keys() == memo.keys(), "the two versions cover different documents"

    print(
        f"{'document':40}{'MeMo chars':>11}{'RAG chars':>10}{'MeMo in RAG':>12}{'RAG in MeMo':>12}{'gaps (chars)':>14}"
    )
    for doc in sorted(rag, key=lambda d: -len(rag[d])):
        r = "".join(t for _, t in sorted(rag[doc]))
        m = "".join(t for _, t in sorted(memo[doc]))
        m_in_r, m_gap = compare(m, windows(r))
        r_in_m, r_gap = compare(r, windows(m))
        name = title[doc].removeprefix("ï»¿")[:39]
        print(
            f"{name:40}{len(m):11,}{len(r):10,}{m_in_r:12.1%}{r_in_m:12.1%}{m_gap:>7} /{r_gap:>5}"
        )


if __name__ == "__main__":
    main()
