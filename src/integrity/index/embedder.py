"""Sentence embeddings. HashingEmbedder is only for offline tests (no semantics)."""
import zlib
from typing import List

import numpy as np


class SentenceEmbedder:
    def __init__(self, name: str, batch_size: int):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(name)
        self.batch_size = batch_size

    def encode(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.model.get_sentence_embedding_dimension()), dtype=np.float32)
        return self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 show_progress_bar=False).astype(np.float32)

    def count_tokens(self, text: str) -> int:
        return len(self.model.tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"])


class HashingEmbedder:
    DIM = 512

    def encode(self, texts: List[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().split():
                vectors[row, zlib.crc32(word.strip(".,;:!?").encode()) % self.DIM] += 1
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1, norms)

    def count_tokens(self, text: str) -> int:
        return int(len(text.split()) * 1.3) + 1


def build_embedder(cfg):
    if cfg["model"] == "hashing":
        return HashingEmbedder()
    return SentenceEmbedder(cfg["model"], cfg["batch_size"])
