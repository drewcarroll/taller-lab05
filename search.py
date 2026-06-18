"""Hybrid search: fuse Pinecone vector results with BM25 keyword results.

Two fusion methods: `hybrid_search` (normalized weighted blend) and `rrf_search`
(Reciprocal Rank Fusion, by rank position).
"""

from bm25 import bm25_index
from embeddings import get_embedding
from pinecone_index import get_index


def embed_query(query: str) -> list[float]:
    """Embed a query into the chunk vector space."""
    return get_embedding(query)


def vector_search(query_embedding: list[float], limit: int = 20) -> list[dict]:
    """Query Pinecone for the nearest chunk vectors; `vector_score` is cosine similarity."""
    index = get_index()
    res = index.query(vector=query_embedding, top_k=limit, include_metadata=True)
    return [{
        "id": match["id"],
        "text": match["metadata"].get("text", ""),
        "metadata": match["metadata"],
        "vector_score": match["score"],
    } for match in res["matches"]]


def keyword_search(query: str, limit: int = 20) -> list[dict]:
    """Run BM25 and relabel its `score` as `bm25_score`."""
    return [{
        "id": r["id"],
        "text": r["text"],
        "metadata": r["metadata"],
        "bm25_score": r["score"],
    } for r in bm25_index.search(query, limit=limit)]


def _normalize(scores: dict[str, float]) -> dict[str, float]:
    """Min-max scale a {id: score} map into 0..1; all-equal scores map to 1.0."""
    if not scores:
        return {}
    lo, hi = min(scores.values()), max(scores.values())
    span = hi - lo
    if span == 0:
        return {k: 1.0 for k in scores}
    return {k: (v - lo) / span for k, v in scores.items()}


def _weighted_fuse(vec_results: list[dict], bm25_results: list[dict],
                   limit: int, vector_weight: float, bm25_weight: float) -> list[dict]:
    """Normalize each method's scores to 0..1 and blend by weight. Returns top `limit`."""
    vec_raw = {r["id"]: r["vector_score"] for r in vec_results}
    bm25_raw = {r["id"]: r["bm25_score"] for r in bm25_results}
    vec_norm = _normalize(vec_raw)
    bm25_norm = _normalize(bm25_raw)

    info: dict[str, dict] = {}
    for r in vec_results + bm25_results:
        info.setdefault(r["id"], {"text": r["text"], "metadata": r["metadata"]})

    merged = []
    for cid in info:
        nv = vec_norm.get(cid, 0.0)
        nb = bm25_norm.get(cid, 0.0)
        merged.append({
            "id": cid,
            "text": info[cid]["text"],
            "metadata": info[cid]["metadata"],
            "vector_score": vec_raw.get(cid, 0.0),
            "bm25_score": bm25_raw.get(cid, 0.0),
            "hybrid_score": vector_weight * nv + bm25_weight * nb,
        })

    merged.sort(key=lambda r: r["hybrid_score"], reverse=True)
    return merged[:limit]


def _rrf_fuse(vec_results: list[dict], bm25_results: list[dict],
              limit: int, k: int = 60) -> list[dict]:
    """Fuse by rank position: each list adds 1/(k + rank + 1) per item. Returns top `limit`."""
    scores: dict[str, float] = {}
    rows: dict[str, dict] = {}
    for results in (vec_results, bm25_results):
        for rank, r in enumerate(results):
            scores[r["id"]] = scores.get(r["id"], 0.0) + 1 / (k + rank + 1)
            rows.setdefault(r["id"], r)

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    results = []
    for cid, score in ranked[:limit]:
        row = rows[cid]
        results.append({
            "id": cid,
            "text": row["text"],
            "metadata": row["metadata"],
            "rrf_score": score,
        })
    return results


def hybrid_search(query: str, limit: int = 10, vector_weight: float = 0.7,
                  bm25_weight: float = 0.3) -> list[dict]:
    """Weighted hybrid search over a wider candidate pool."""
    pool = limit * 3
    vec = vector_search(embed_query(query), limit=pool)
    kw = keyword_search(query, limit=pool)
    return _weighted_fuse(vec, kw, limit, vector_weight, bm25_weight)


def rrf_search(query: str, limit: int = 10, k: int = 60) -> list[dict]:
    """RRF hybrid search over a wider candidate pool."""
    pool = limit * 3
    vec = vector_search(embed_query(query), limit=pool)
    kw = keyword_search(query, limit=pool)
    return _rrf_fuse(vec, kw, limit, k)


def run_search(query: str, limit: int = 10, vector_weight: float = 0.7,
               bm25_weight: float = 0.3, method: str = "weighted") -> dict:
    """Run both searches once and return the two candidate lists plus the fused ranking.

    Embeds and queries each backend a single time, so the UI can show every
    stage of the pipeline without re-running the search per panel.
    """
    pool = limit * 3
    vec = vector_search(embed_query(query), limit=pool)
    kw = keyword_search(query, limit=pool)

    if method == "rrf":
        fused = _rrf_fuse(vec, kw, limit)
    else:
        fused = _weighted_fuse(vec, kw, limit, vector_weight, bm25_weight)

    return {
        "method": method,
        "vector_results": vec[:limit],
        "bm25_results": kw[:limit],
        "results": fused,
        "count": len(fused),
    }


if __name__ == "__main__":
    from indexing import index_document
    import time

    try:
        get_index().delete(delete_all=True)
    except Exception:
        pass
    bm25_index.__init__()

    index_document("doc1", "Hybrid Search",
                   "Hybrid search combines vector-based semantic search with keyword "
                   "search. Vector search understands meaning and context, while keyword "
                   "search handles exact term matching and rare terms.")
    index_document("doc2", "BM25 Algorithm",
                   "BM25 is a ranking function that scores documents by term frequency "
                   "and inverse document frequency, with length normalization.")
    time.sleep(3)

    q = "how does semantic search understand meaning"
    print(f"\nweighted hybrid_search('{q}'):")
    for r in hybrid_search(q, limit=3):
        print(f"  {r['metadata']['title']:14} hybrid={r['hybrid_score']:.3f} "
              f"vec={r['vector_score']:.3f} bm25={r['bm25_score']:.3f}")

    print(f"\nrrf_search('{q}'):")
    for r in rrf_search(q, limit=3):
        print(f"  {r['metadata']['title']:14} rrf={r['rrf_score']:.4f}")
