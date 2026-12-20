"""Hybrid search: FTS5 keyword ranks + embedding cosine ranks, fused with RRF."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .chunking import Chunk
from .embeddings import Embedder
from .store import Store

STOPWORDS = set(
    """a an and are as at be by did do does for from had has have how i in is it its
    me my of on or our so that the their them then there these this to was we were
    what when where which who why will with would you your about after before
    should can could much many any""".split()
)
_TOKEN = re.compile(r"[A-Za-z0-9]+")


def fts_query(question: str) -> str:
    terms = [t.lower() for t in _TOKEN.findall(question)]
    terms = [t for t in terms if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]
    return " OR ".join(f'"{t}"' for t in dict.fromkeys(terms))


@dataclass
class Hit:
    chunk: Chunk
    score: float  # fused RRF score
    cosine: float  # similarity of the query to this chunk
    keyword_rank: int | None
    vector_rank: int | None


class HybridSearcher:
    def __init__(self, store: Store, embedder: Embedder, rrf_k: int = 60, candidates: int = 30):
        self.store = store
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.candidates = candidates
        self._ids, self._mat = store.all_vectors()

    def refresh(self):
        self._ids, self._mat = self.store.all_vectors()

    def search(self, query: str, k: int = 5, mode: str = "hybrid") -> list[Hit]:
        """mode: "hybrid" (default), "keyword" or "vector" (the last two for ablations)."""
        if len(self._ids) == 0:
            return []
        q = self.embedder.embed_query(query)
        sims = self._mat @ q
        order = np.argsort(-sims)[: self.candidates]
        vec_rank = {int(self._ids[i]): r for r, i in enumerate(order, start=1)}
        cos = {int(self._ids[i]): float(sims[i]) for i in range(len(self._ids))}
        kw_rank = {cid: r for r, (cid, _) in enumerate(self.store.keyword_search(fts_query(query), self.candidates), 1)}

        fused: dict[int, float] = {}
        used = {"hybrid": (vec_rank, kw_rank), "keyword": (kw_rank,), "vector": (vec_rank,)}[mode]
        for ranks in used:
            for cid, r in ranks.items():
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (self.rrf_k + r)
        best = sorted(fused, key=lambda c: -fused[c])[:k]
        return [Hit(self.store.chunk(c), fused[c], cos[c], kw_rank.get(c), vec_rank.get(c)) for c in best]
