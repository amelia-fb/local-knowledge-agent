"""Local text embeddings.

``OllamaEmbedder`` calls a model served by Ollama on this machine.
``HashingEmbedder`` needs nothing at all: it hashes words and character
trigrams into a fixed-size vector. It is weaker, but it keeps tests and
offline use working without Ollama.
"""
from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

from .ollama import OllamaHTTP


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class OllamaEmbedder:
    """nomic-embed-text expects task prefixes on queries and documents."""

    def __init__(self, model: str = "nomic-embed-text", http: OllamaHTTP | None = None, batch: int = 32):
        self.model = model
        self.name = f"ollama:{model}"
        self.http = http or OllamaHTTP()
        self.batch = batch

    def _embed(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), self.batch):
            resp = self.http.post("/api/embed", {"model": self.model, "input": texts[i : i + self.batch]})
            out.extend(resp["embeddings"])
        return _normalise(np.asarray(out, dtype=np.float32))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed([f"search_document: {t}" for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([f"search_query: {text}"])[0]


_WORD = re.compile(r"[a-z0-9]+")


class HashingEmbedder:
    name = "hashing:512"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _features(self, text: str):
        words = _WORD.findall(text.lower())
        for w in words:
            yield "w:" + w, 1.0
            padded = f" {w} "
            for i in range(len(padded) - 2):
                yield "c:" + padded[i : i + 3], 0.3

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for feat, weight in self._features(text):
            h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += weight if (h >> 63) & 1 else -weight
        return v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalise(np.stack([self._vec(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]
