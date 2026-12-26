"""Exact cosine search (FAISS inner product on normalized vectors) with self-exclusion."""
from collections import Counter
from typing import List, Tuple

import faiss
import numpy as np


class VectorStore:
    def __init__(self):
        self.index = None
        self.meta: List[Tuple[str, object]] = []  # (doc_id, payload)
        self.per_doc = Counter()

    def add(self, doc_id: str, payloads: list, vectors: np.ndarray) -> None:
        if not payloads:
            return
        if self.index is None:
            self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.meta += [(doc_id, p) for p in payloads]
        self.per_doc[doc_id] += len(payloads)

    def search(self, vectors: np.ndarray, k: int, exclude: str) -> list:
        """Per query row: up to k (doc_id, payload, cosine) from other documents."""
        if self.index is None or not len(vectors):
            return [[] for _ in vectors]
        # ask for extra hits so the query document cannot crowd out real neighbours
        scores, ids = self.index.search(vectors, min(k + self.per_doc[exclude], len(self.meta)))
        return [[(*self.meta[i], float(s)) for s, i in zip(row_s, row_i)
                 if i >= 0 and self.meta[i][0] != exclude][:k]
                for row_s, row_i in zip(scores, ids)]
