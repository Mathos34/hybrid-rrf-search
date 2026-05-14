"""Dense embedding index using sentence-transformers."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class DenseIndex:
    def __init__(self, docs, model_name: str = DEFAULT_MODEL,
                 cache_path: Path | None = None, batch_size: int = 64):
        self.docs = docs
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        if cache_path is not None and cache_path.exists():
            embs = np.load(cache_path)
            if embs.shape[0] != len(docs):
                embs = None
            else:
                self.embeddings = embs
                return
        texts = [d.text for d in docs]
        embs = self.model.encode(texts, batch_size=batch_size, show_progress_bar=True,
                                 normalize_embeddings=True)
        embs = np.asarray(embs, dtype=np.float32)
        self.embeddings = embs
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, embs)

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        q_emb = self.model.encode([query], normalize_embeddings=True)
        scores = (self.embeddings @ q_emb[0]).astype(np.float32)
        top_idx = np.argsort(scores)[::-1][:k]
        return [(int(i), float(scores[i])) for i in top_idx]
