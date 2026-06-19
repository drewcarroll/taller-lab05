"""Production RAG API: hybrid retrieval + Groq generation, wrapped in the
production patterns from this lab.

    POST /query     -> rate-limit, cache, retrieve, generate, cite (the full pipeline)
    POST /index     -> chunk + index a document (Lab 04 pipeline)
    POST /evaluate  -> run Precision@K / MRR / LLM-as-judge over a dataset
    GET  /metrics   -> RAG metrics + cache stats
    GET  /health    -> liveness + indexed document count
    GET  /          -> the visualization UI
"""

import logging

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from bm25 import bm25_index
from embeddings import get_embedding
from evaluation import run_evaluation
from indexing import index_document
from pinecone_index import get_index
from rag import generate_answer, metrics
from rate_limiter import rate_limiter
from search import hybrid_search
from semantic_cache import semantic_cache

logger = logging.getLogger("uvicorn.error")

app = FastAPI(title="Production RAG", version="0.1.0")

# Warm the Pinecone handle (creating the index if needed) at startup.
get_index()


def embed_query(query: str) -> list[float]:
    """Embed a query into the 256-dim chunk vector space (model2vec, local)."""
    return get_embedding(query)


async def retrieve(query: str, limit: int = 5) -> list[dict]:
    """Hybrid (vector + BM25) retrieval, reused from Lab 04. Returns chunks."""
    return hybrid_search(query, limit=limit)


def _estimate_tokens(*texts: str) -> int:
    """Rough token count (~4 chars/token) for rate-limit accounting."""
    return sum(len(t) for t in texts) // 4


# --- request models -------------------------------------------------------

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    limit: int = Field(5, ge=1, le=20)
    use_cache: bool = Field(True)
    client_id: str = Field("default", min_length=1)


class IndexRequest(BaseModel):
    doc_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)


class EvalDatasetItem(BaseModel):
    query: str = Field(..., min_length=1)
    relevant_doc_ids: list[str] = Field(default_factory=list)


class EvaluateRequest(BaseModel):
    dataset: list[EvalDatasetItem]
    k: int = Field(5, ge=1, le=20)


# --- endpoints ------------------------------------------------------------

@app.get("/")
def index_page() -> FileResponse:
    return FileResponse("static/index.html")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "bm25_docs": bm25_index.total_docs}


@app.post("/query")
async def query_endpoint(req: QueryRequest) -> dict:
    """The full RAG pipeline: rate-limit, cache, retrieve, generate, record."""
    # 1. Rate limit (raises 429 if the client is over its budget).
    rate_limiter.check_rate_limit(req.client_id)

    try:
        # 2. Embed the query once — reused for the cache and the retriever.
        query_embedding = embed_query(req.query)

        # 3. Semantic cache: a near-duplicate question returns instantly.
        if req.use_cache:
            cached = semantic_cache.get(query_embedding)
            if cached is not None:
                metrics.total_queries += 1
                metrics.cache_hits += 1
                return {**cached, "cache_hit": True, "latency_ms": 0.0}

        # 4. Hybrid retrieval (Lab 04).
        chunks = await retrieve(req.query, limit=req.limit)

        # 5. Generate a cited answer (updates RAG metrics internally).
        response = await generate_answer(req.query, chunks, cache_hit=False)
        result = response.to_dict()

        # 6. Cache the fresh answer for future similar queries.
        if req.use_cache:
            semantic_cache.put(req.query, query_embedding, result)

        # 7. Record token usage for the client's rate-limit window.
        context_text = "".join(c.get("text", "") for c in chunks)
        rate_limiter.record_tokens(
            req.client_id, _estimate_tokens(req.query, response.answer, context_text)
        )

        return result
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("query failed")
        raise HTTPException(status_code=500, detail={"error": "query_failed", "message": str(exc)})


@app.post("/index")
def index_endpoint(req: IndexRequest) -> dict:
    try:
        return index_document(req.doc_id, req.title, req.text)
    except Exception as exc:
        logger.exception("index failed")
        raise HTTPException(status_code=500, detail={"error": "index_failed", "message": str(exc)})


@app.post("/evaluate")
async def evaluate_endpoint(req: EvaluateRequest) -> dict:
    """Score retrieval + generation over a dataset using the live pipeline."""
    async def retrieval_fn(query: str) -> list[dict]:
        return await retrieve(query, limit=req.k)

    async def generation_fn(query: str, chunks: list[dict]):
        return await generate_answer(query, chunks)

    try:
        dataset = [item.model_dump() for item in req.dataset]
        result = await run_evaluation(dataset, retrieval_fn, generation_fn, k=req.k)
        return result.to_dict()
    except Exception as exc:
        logger.exception("evaluate failed")
        raise HTTPException(status_code=500, detail={"error": "evaluate_failed", "message": str(exc)})


@app.get("/metrics")
def metrics_endpoint() -> dict:
    return {"rag": metrics.to_dict(), "cache": {"size": semantic_cache.size}}
