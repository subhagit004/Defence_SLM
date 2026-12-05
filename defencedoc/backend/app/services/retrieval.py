"""Local BM25 retrieval (no network, no embeddings model required)."""
from __future__ import annotations

import math
from collections import Counter

from .textutils import content_tokens


class BM25:
    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [content_tokens(c["text"]) for c in chunks]
        self.avg = (sum(map(len, self.docs)) / len(self.docs)) if self.docs else 0
        df: Counter = Counter()
        for d in self.docs:
            df.update(set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    def search(self, query: str, k: int = 4) -> list[dict]:
        q = content_tokens(query)
        res = []
        for i, tf in enumerate(self.tf):
            dl = len(self.docs[i]) or 1
            s = 0.0
            for t in q:
                if t in tf:
                    s += self.idf.get(t, 0) * tf[t] * (self.k1 + 1) / (tf[t] + self.k1 * (1 - self.b + self.b * dl / (self.avg or 1)))
            if s > 0:
                res.append({**self.chunks[i], "score": round(s, 3)})
        return sorted(res, key=lambda r: -r["score"])[:k]
