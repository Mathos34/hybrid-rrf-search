"""Fetch ~5000 cs.LG / cs.AI arXiv abstracts and save to data/abstracts.jsonl.

Tries the HuggingFace `gfissore/arxiv-abstracts-2021` dataset in streaming mode
first; falls back to the `arxiv` package querying the live API if HF is not
available or fails.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "abstracts.jsonl"
TARGET = 5000
CATS_OF_INTEREST = {"cs.LG", "cs.AI", "cs.CL", "cs.CV"}


def via_huggingface() -> bool:
    try:
        from datasets import load_dataset
    except Exception as e:
        print(f"datasets not available: {e}", file=sys.stderr)
        return False
    print("Streaming gfissore/arxiv-abstracts-2021 from HuggingFace...")
    try:
        ds = load_dataset("gfissore/arxiv-abstracts-2021", split="train", streaming=True)
    except Exception as e:
        print(f"HF dataset load failed: {e}", file=sys.stderr)
        return False
    n = 0
    with open(OUT, "w", encoding="utf-8") as f:
        for ex in ds:
            cats = ex.get("categories", "")
            if isinstance(cats, list):
                cat_list = cats
                cat_str = " ".join(cats)
            else:
                cat_str = cats
                cat_list = cats.split()
            if not (set(cat_list) & CATS_OF_INTEREST):
                continue
            f.write(json.dumps({
                "id": ex.get("id", ""),
                "title": ex.get("title", ""),
                "abstract": ex.get("abstract", ""),
                "categories": cat_str,
            }, ensure_ascii=False) + "\n")
            n += 1
            if n % 200 == 0:
                print(f"  {n} / {TARGET}")
            if n >= TARGET:
                break
    print(f"HF: wrote {n} abstracts to {OUT}")
    return n >= TARGET


def via_arxiv_api() -> bool:
    try:
        import arxiv
    except Exception as e:
        print(f"arxiv package not available: {e}", file=sys.stderr)
        return False
    print("Querying arxiv.org via arxiv package (slower, paginated)...")
    client = arxiv.Client(page_size=200, delay_seconds=3.0, num_retries=3)
    search = arxiv.Search(
        query="cat:cs.LG OR cat:cs.AI OR cat:cs.CL OR cat:cs.CV",
        max_results=TARGET, sort_by=arxiv.SortCriterion.SubmittedDate,
        sort_order=arxiv.SortOrder.Descending,
    )
    n = 0
    t0 = time.time()
    with open(OUT, "w", encoding="utf-8") as f:
        for r in client.results(search):
            f.write(json.dumps({
                "id": r.get_short_id(),
                "title": r.title,
                "abstract": r.summary,
                "categories": " ".join(c for c in r.categories),
            }, ensure_ascii=False) + "\n")
            n += 1
            if n % 100 == 0:
                print(f"  {n} / {TARGET}  ({time.time()-t0:.0f}s elapsed)")
    print(f"arxiv API: wrote {n} abstracts to {OUT}")
    return n > 0


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        n = sum(1 for _ in open(OUT, encoding="utf-8"))
        if n >= TARGET:
            print(f"Already have {n} abstracts at {OUT}")
            return
    if via_huggingface():
        return
    if via_arxiv_api():
        return
    sys.exit("Failed to fetch abstracts from any source.")


if __name__ == "__main__":
    main()
