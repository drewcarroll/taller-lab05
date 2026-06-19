"""Semantic cache: reuse a past answer when a new query means the same thing.

Each entry stores the query's embedding alongside its response. A lookup
embeds nothing itself — it takes a query embedding, scans entries by cosine
similarity, and returns the best match's response if it clears the threshold.
This turns near-duplicate questions into instant cache hits.
"""

import math
import time


class CacheEntry:
    """One cached query/response pair with its embedding and expiry clock."""

    def __init__(self, query: str, embedding: list[float], response: dict,
                 created_at: float, ttl_seconds: float = 3600):
        self.query = query
        self.embedding = embedding
        self.response = response
        self.created_at = created_at
        self.ttl_seconds = ttl_seconds

    def is_expired(self, now: float) -> bool:
        return now - self.created_at >= self.ttl_seconds


class SemanticCache:
    """Cosine-similarity cache over query embeddings, with TTL and capacity."""

    def __init__(self, similarity_threshold: float = 0.95, max_entries: int = 1000):
        self.similarity_threshold = similarity_threshold
        self.max_entries = max_entries
        self._entries: list[CacheEntry] = []

    @staticmethod
    def cosine_similarity(a: list[float], b: list[float]) -> float:
        """Cosine similarity of two equal-length vectors; 0.0 if either is zero."""
        dot = 0.0
        norm_a = 0.0
        norm_b = 0.0
        for x, y in zip(a, b):
            dot += x * y
            norm_a += x * x
            norm_b += y * y
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))

    def _purge_expired(self, now: float) -> None:
        self._entries = [e for e in self._entries if not e.is_expired(now)]

    def get(self, query_embedding: list[float]) -> dict | None:
        """Return the best matching response at/above threshold, else None."""
        self._purge_expired(time.time())

        best_response = None
        best_sim = self.similarity_threshold
        for entry in self._entries:
            sim = self.cosine_similarity(query_embedding, entry.embedding)
            if sim >= best_sim:
                best_sim = sim
                best_response = entry.response
        return best_response

    def put(self, query: str, query_embedding: list[float], response: dict,
            ttl_seconds: float = 3600) -> None:
        """Store a new entry, evicting the oldest 25% first if at capacity."""
        now = time.time()
        self._purge_expired(now)

        if len(self._entries) >= self.max_entries:
            drop = max(1, self.max_entries // 4)
            self._entries = self._entries[drop:]

        self._entries.append(
            CacheEntry(query, query_embedding, response, now, ttl_seconds)
        )

    @property
    def size(self) -> int:
        return len(self._entries)


# Process-wide cache shared by the API.
semantic_cache = SemanticCache()


if __name__ == "__main__":
    cache = SemanticCache()

    emb = [1.0, 0.0, 0.0]
    cache.put("what is bm25?", emb, {"answer": "BM25 is a ranking function."})

    # Exact embedding -> hit.
    hit = cache.get([1.0, 0.0, 0.0])
    print("exact-match hit:", hit)

    # Orthogonal embedding -> miss.
    miss = cache.get([0.0, 1.0, 0.0])
    print("different-embedding miss:", miss)

    # TTL expiry.
    short = SemanticCache()
    short.put("q", emb, {"answer": "x"}, ttl_seconds=1)
    short._entries[0].created_at -= 2  # simulate 2s passing
    print("expired entry returns:", short.get(emb), "| size after purge:", short.size)

    # 25% eviction at capacity.
    cap = SemanticCache(max_entries=4)
    for i in range(4):
        cap.put(f"q{i}", [float(i), 1.0], {"answer": i})
    print("size at capacity:", cap.size)
    cap.put("q4", [9.0, 1.0], {"answer": 4})
    print("size after adding one past capacity:", cap.size, "(dropped 25% then appended)")
