# Lab 05 — Production RAG

A retrieval-augmented generation system that answers questions using only the documents it retrieves, with citations. It wraps the Lab 04 hybrid search in the patterns a real RAG service needs: per-client rate limiting, a semantic cache, LLM-as-judge evaluation, and a live metrics endpoint. The page visualizes the whole pipeline — rate limit, cache, retrieval, and generation — so you can watch what happens behind each query.

Live: https://taller-lab05.onrender.com

[![Production RAG — click to open the live app](docs/preview.png)](https://taller-lab05.onrender.com)

(Free tier sleeps when idle — first request may take ~30-60s to wake. The three sample docs re-seed themselves on each cold start, so there's always something to ask about. Documents you index yourself land in Pinecone and persist; the in-memory BM25 index resets on restart.)

## How a query works

Each `POST /query` runs the same pipeline, and the UI lights up one stage at a time:

- **Rate limit** — a sliding window per `client_id` (20/min, 200/hour). Over budget returns 429.
- **Semantic cache** — the query is embedded once; if a past query is ≥0.95 cosine-similar, its answer is returned instantly (`cache_hit: true`, ~0ms) with no retrieval or LLM call.
- **Hybrid retrieve** — on a miss, Lab 04's vector + BM25 search fetches the most relevant chunks.
- **Groq generate** — the chunks become numbered context; Groq answers using only that context and cites sources as `[Source N]`. The answer is cached and token usage recorded.

## Production patterns

- **Rate limiting** — sliding-window request counts plus per-minute token tracking, keyed by client.
- **Semantic caching** — cosine similarity over query embeddings; TTL expiry and oldest-25% eviction at capacity.
- **LLM-as-judge** — Groq scores generation quality without human labels.
- **Metrics** — `/metrics` exposes total queries, average latency, cache-hit rate, errors, and cache size.

## Evaluation

`POST /evaluate` scores a dataset on two axes:

- **Retrieval** — Precision@K (fraction of top-K that's relevant) and MRR (rank of the first relevant doc). These need ground-truth `relevant_doc_ids`.
- **Generation** — Groq judges *faithfulness* (is the answer grounded in the context?) and *relevance* (does it address the question?), each 0–1.

## Files

- `rag.py` — system prompt, `generate_answer` (Groq), the `RAGMetrics` singleton, and citation formatting.
- `rate_limiter.py` — sliding-window per-client rate limiter with token tracking.
- `semantic_cache.py` — cosine-similarity cache over query embeddings, with TTL and eviction.
- `evaluation.py` — Precision@K, MRR, and the two Groq LLM-judges, tied together by `run_evaluation`.
- `search.py`, `indexing.py`, `bm25.py`, `embeddings.py`, `pinecone_index.py` — the Lab 04 hybrid retrieval stack, reused as-is.
- `main.py` — FastAPI app wiring the pipeline together, plus the UI at `/`.
- `static/index.html` — the query + pipeline-visualization frontend.
- `requirements.txt` — dependencies. `pyproject.toml` is for local dev with `uv`.

## API

- `POST /query` — `{ query, limit?, use_cache?, client_id? }` → `{ answer, sources, latency_ms, cache_hit }`.
- `POST /index` — `{ doc_id, title, text }` → indexes the document, returns stats.
- `POST /evaluate` — `{ dataset: [{ query, relevant_doc_ids }], k }` → averaged metrics + per-query details.
- `GET /metrics` — `{ rag: {...}, cache: { size } }`.
- `GET /health` — `{ status, bm25_docs }`.

## Run locally

```bash
uv sync
uvicorn main:app --reload
```

Needs `PINECONE_API_KEY` and `GROQ_API_KEY` in a `.env` file. `GROQ_MODEL` defaults to `openai/gpt-oss-20b`.

## Deploy (Render)

- Containerized via `Dockerfile`; `render.yaml` configures the service as a Blueprint.
- Set `PINECONE_API_KEY` and `GROQ_API_KEY` as secrets in the Render dashboard.
- `GROQ_MODEL` is set in `render.yaml` and can be overridden via env.
