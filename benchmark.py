"""Build BM25 + dense indices over the abstracts and benchmark RRF vs each method.

Pseudo-relevance: for each query, we rerank the union of top-K results from
BM25 and dense with a cross-encoder. The cross-encoder's top-10 is the gold
relevance set. We then compute Precision@10 of BM25, dense, and RRF against it.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sentence_transformers import CrossEncoder

from src.bm25_index import BM25Index
from src.data import load_jsonl
from src.dense_index import DEFAULT_MODEL, DenseIndex
from src.queries import QUERIES
from src.rrf import reciprocal_rank_fusion

CROSS_ENCODER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def precision_at_k(retrieved: list[int], gold: set[int], k: int = 10) -> float:
    top = retrieved[:k]
    if not top:
        return 0.0
    return sum(1 for i in top if i in gold) / k


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/abstracts.jsonl")
    parser.add_argument("--n-docs", type=int, default=5000)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--pool-k", type=int, default=30)
    parser.add_argument("--out", type=str, default="runs")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading abstracts from {args.data} (limit {args.n_docs})...")
    docs = load_jsonl(Path(args.data), limit=args.n_docs)
    print(f"  loaded {len(docs)} docs")

    print("Building BM25 index...")
    t0 = time.time()
    bm25 = BM25Index(docs)
    bm25_build_s = time.time() - t0
    print(f"  built BM25 in {bm25_build_s:.1f}s")

    print(f"Building dense index ({DEFAULT_MODEL})...")
    cache = Path(args.out) / "dense_embeddings.npy"
    t0 = time.time()
    dense = DenseIndex(docs, cache_path=cache)
    dense_build_s = time.time() - t0
    print(f"  built dense in {dense_build_s:.1f}s")

    print(f"Loading cross-encoder judge {CROSS_ENCODER_NAME}...")
    judge = CrossEncoder(CROSS_ENCODER_NAME)

    per_query = []
    bm25_lat, dense_lat, rrf_lat = [], [], []
    p10 = {"bm25": [], "dense": [], "rrf": []}

    for q in QUERIES:
        # Time each retriever in isolation.
        t = time.perf_counter()
        bm25_top = bm25.search(q, k=args.top_k)
        bm25_lat.append(time.perf_counter() - t)

        t = time.perf_counter()
        dense_top = dense.search(q, k=args.top_k)
        dense_lat.append(time.perf_counter() - t)

        t = time.perf_counter()
        bm25_pool = bm25.search(q, k=args.pool_k)
        dense_pool = dense.search(q, k=args.pool_k)
        rrf_top = reciprocal_rank_fusion([bm25_pool, dense_pool], top_k=args.top_k)
        rrf_lat.append(time.perf_counter() - t)

        bm25_ids = [i for i, _ in bm25_pool]
        dense_ids = [i for i, _ in dense_pool]
        union = list(dict.fromkeys(bm25_ids + dense_ids))
        pairs = [(q, docs[i].text) for i in union]
        scores = judge.predict(pairs, show_progress_bar=False).tolist()
        order = sorted(zip(union, scores, strict=False), key=lambda x: x[1], reverse=True)
        gold = {i for i, _ in order[: args.top_k]}

        p10["bm25"].append(precision_at_k([i for i, _ in bm25_top], gold))
        p10["dense"].append(precision_at_k([i for i, _ in dense_top], gold))
        p10["rrf"].append(precision_at_k([i for i, _ in rrf_top], gold))

        per_query.append({
            "query": q,
            "bm25_p10": p10["bm25"][-1],
            "dense_p10": p10["dense"][-1],
            "rrf_p10": p10["rrf"][-1],
            "bm25_top3": [{"id": docs[i].id, "title": docs[i].title} for i, _ in bm25_top[:3]],
            "dense_top3": [{"id": docs[i].id, "title": docs[i].title} for i, _ in dense_top[:3]],
            "rrf_top3": [{"id": docs[i].id, "title": docs[i].title} for i, _ in rrf_top[:3]],
        })

    mean_p10 = {k: float(np.mean(v)) for k, v in p10.items()}
    print("\nMean Precision@10 (vs cross-encoder pseudo-relevance):")
    for k, v in mean_p10.items():
        print(f"  {k:6s}: {v*100:.1f}%")
    print("\nMean latency per query (ms):")
    print(f"  bm25 : {np.mean(bm25_lat)*1000:.2f}")
    print(f"  dense: {np.mean(dense_lat)*1000:.2f}")
    print(f"  rrf  : {np.mean(rrf_lat)*1000:.2f}")

    metrics = {
        "n_docs": len(docs),
        "n_queries": len(QUERIES),
        "top_k": args.top_k,
        "pool_k": args.pool_k,
        "mean_p10": mean_p10,
        "latency_ms": {
            "bm25": float(np.mean(bm25_lat) * 1000),
            "dense": float(np.mean(dense_lat) * 1000),
            "rrf": float(np.mean(rrf_lat) * 1000),
        },
        "per_query": per_query,
        "dense_model": DEFAULT_MODEL,
        "judge_model": CROSS_ENCODER_NAME,
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
