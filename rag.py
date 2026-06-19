"""RAG core: turn a query + retrieved chunks into a cited answer via Groq.

Holds the system prompt, the response shape, a process-wide metrics tracker,
and the context-building + generation logic. Retrieval lives in search.py;
this module only does the "augmented generation" half.
"""

import os
import time

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
_client = Groq(api_key=os.environ["GROQ_API_KEY"])

# How much of each source chunk to echo back in the response's sources list.
_PREVIEW_CHARS = 200

SYSTEM_PROMPT = """You are a precise question-answering assistant. Answer the \
user's question using ONLY the numbered sources provided in the context. Follow \
these rules exactly:

- Cite every claim with the source it came from, using [Source N] notation.
- If the sources do not contain enough information to answer, say so plainly \
("The provided sources do not contain enough information to answer this.") \
instead of guessing or using outside knowledge.
- Do not invent sources or cite a source number that was not provided.
- Be concise and factual."""


class RAGResponse:
    """The result of one RAG query: the answer, its sources, and timing."""

    def __init__(self, answer: str, sources: list[dict],
                 latency_ms: float, cache_hit: bool):
        self.answer = answer
        self.sources = sources          # [{index, text, metadata}]
        self.latency_ms = latency_ms
        self.cache_hit = cache_hit

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "sources": self.sources,
            "latency_ms": self.latency_ms,
            "cache_hit": self.cache_hit,
        }


class RAGMetrics:
    """Process-wide counters for query volume, latency, cache hits, and errors."""

    def __init__(self):
        self.total_queries = 0
        self.total_latency_ms = 0.0
        self.cache_hits = 0
        self.errors = 0

    @property
    def avg_latency_ms(self) -> float:
        if self.total_queries == 0:
            return 0.0
        return self.total_latency_ms / self.total_queries

    @property
    def cache_hit_rate(self) -> float:
        if self.total_queries == 0:
            return 0.0
        return self.cache_hits / self.total_queries

    def to_dict(self) -> dict:
        return {
            "total_queries": self.total_queries,
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "cache_hit_rate": round(self.cache_hit_rate, 4),
            "errors": self.errors,
        }


# One tracker shared by every request and by the cache-hit path in main.py.
metrics = RAGMetrics()


def build_context(chunks: list[dict]) -> tuple[str, list[dict]]:
    """Format retrieved chunks into a numbered context block.

    Returns the prompt-ready text block and the parallel `sources` list (with
    a truncated preview) that ships back in the response.
    """
    lines = []
    sources = []
    for i, chunk in enumerate(chunks, start=1):
        metadata = chunk.get("metadata", {})
        title = metadata.get("title", "Untitled")
        text = chunk.get("text", "")
        lines.append(f"[Source {i}] {title}\n{text}")
        sources.append({
            "index": i,
            "text": text[:_PREVIEW_CHARS],
            "metadata": metadata,
        })
    return "\n\n".join(lines), sources


async def generate_answer(query: str, chunks: list[dict],
                          cache_hit: bool = False) -> RAGResponse:
    """Generate a cited answer for `query` grounded in `chunks` via Groq.

    Measures latency, updates the global metrics tracker, and returns a
    RAGResponse. Increments the error counter and re-raises on failure.
    """
    start = time.time()
    context, sources = build_context(chunks)

    user_message = (
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\n"
        "Answer using only the sources above, citing them as [Source N]."
        if chunks else
        f"Context:\n(no sources retrieved)\n\nQuestion: {query}\n\n"
        "Answer using only the sources above, citing them as [Source N]."
    )

    try:
        resp = _client.chat.completions.create(
            model=_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.2,
            max_tokens=1024,
            reasoning_effort="low",
        )
        answer = (resp.choices[0].message.content or "").strip()
    except Exception:
        metrics.errors += 1
        raise

    latency_ms = (time.time() - start) * 1000
    metrics.total_queries += 1
    metrics.total_latency_ms += latency_ms

    return RAGResponse(
        answer=answer,
        sources=sources,
        latency_ms=round(latency_ms, 2),
        cache_hit=cache_hit,
    )


if __name__ == "__main__":
    import asyncio

    fake_chunks = [
        {"text": "BM25 scores documents by term frequency and inverse document "
                 "frequency, with length normalization.",
         "metadata": {"title": "BM25 Algorithm"}},
        {"text": "Vector search embeds text into a high-dimensional space and "
                 "ranks by cosine similarity, capturing meaning over keywords.",
         "metadata": {"title": "Vector Search"}},
    ]

    async def demo():
        r = await generate_answer("How does BM25 score documents?", fake_chunks)
        print("ANSWER:\n", r.answer)
        print("\nSOURCES:", len(r.sources), "| latency_ms:", r.latency_ms,
              "| cache_hit:", r.cache_hit)

        # Empty context should trigger the "insufficient information" rule.
        r2 = await generate_answer("What is the capital of France?", [])
        print("\nEMPTY-CONTEXT ANSWER:\n", r2.answer)

        print("\nMETRICS:", metrics.to_dict())

    asyncio.run(demo())
