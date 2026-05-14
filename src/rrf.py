"""Reciprocal Rank Fusion (RRF) of multiple ranked lists.

For each document, RRF score = sum over rankers of 1 / (k + rank). The original
paper recommends k=60 as a robust default. Documents not present in a ranker's
top-N are simply not added by that ranker.
"""
from __future__ import annotations

from collections import defaultdict


def reciprocal_rank_fusion(rankings: list[list[tuple[int, float]]],
                           k: int = 60, top_k: int = 10) -> list[tuple[int, float]]:
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, (doc_id, _score) in enumerate(ranking):
            scores[doc_id] += 1.0 / (k + rank + 1)
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [(int(i), float(s)) for i, s in ordered[:top_k]]
