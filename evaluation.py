"""RAG evaluation: retrieval-quality metrics plus LLM-as-judge generation scores.

Retrieval is scored with deterministic math (Precision@K, MRR). Generation is
scored by asking Groq to judge faithfulness (is the answer grounded in the
context?) and relevance (does it address the question?) on a 0..1 scale.
run_evaluation ties both halves together over a dataset.
"""

import json
import os

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
_judge = Groq(api_key=os.environ["GROQ_API_KEY"])


class EvalResult:
    """Averaged metrics across an evaluation run, plus per-query detail."""

    def __init__(self, precision_at_k: float, mrr: float,
                 faithfulness: float, relevance: float, details: list[dict]):
        self.precision_at_k = precision_at_k
        self.mrr = mrr
        self.faithfulness = faithfulness
        self.relevance = relevance
        self.details = details

    def to_dict(self) -> dict:
        return {
            "precision_at_k": round(self.precision_at_k, 4),
            "mrr": round(self.mrr, 4),
            "faithfulness": round(self.faithfulness, 4),
            "relevance": round(self.relevance, 4),
            "details": self.details,
        }


def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of the top-K retrieved docs that are relevant. 0.0 if top-K empty."""
    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return hits / k


def mean_reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """1 / rank of the first relevant doc (1-indexed). 0.0 if none found."""
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def _judge_score(prompt: str) -> dict:
    """Run a judge prompt and parse its JSON {score, explanation}.

    Returns score 0.0 with the raw text as explanation if parsing fails.
    """
    try:
        resp = _judge.chat.completions.create(
            model=_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=512,
            reasoning_effort="low",
            response_format={"type": "json_object"},
        )
        raw = (resp.choices[0].message.content or "").strip()
        data = json.loads(raw)
        return {
            "score": float(data.get("score", 0.0)),
            "explanation": str(data.get("explanation", "")),
        }
    except Exception as exc:
        return {"score": 0.0, "explanation": f"judge parse/error: {exc}"}


def llm_judge_faithfulness(query: str, answer: str, context: str) -> dict:
    """Score whether `answer` is supported by `context` (0.0-1.0)."""
    prompt = f"""You are evaluating whether an answer is faithful to its source context.

Context:
{context}

Question: {query}

Answer: {answer}

Score faithfulness on this rubric:
- 1.0 = every claim in the answer is fully supported by the context
- 0.5 = the answer is partially supported; some claims are not in the context
- 0.0 = the answer contradicts the context or fabricates information not present

Respond with ONLY a JSON object: {{"score": <float 0.0-1.0>, "explanation": "<one sentence>"}}"""
    return _judge_score(prompt)


def llm_judge_relevance(query: str, answer: str) -> dict:
    """Score whether `answer` actually addresses `query` (0.0-1.0)."""
    prompt = f"""You are evaluating whether an answer addresses the question asked.

Question: {query}

Answer: {answer}

Score relevance on this rubric:
- 1.0 = the answer directly and completely addresses the question
- 0.5 = the answer is partially on-topic but incomplete or partly off-topic
- 0.0 = the answer does not address the question at all

Respond with ONLY a JSON object: {{"score": <float 0.0-1.0>, "explanation": "<one sentence>"}}"""
    return _judge_score(prompt)


async def run_evaluation(eval_dataset: list[dict], retrieval_fn, generation_fn,
                         k: int = 5) -> EvalResult:
    """Score retrieval and generation over a dataset.

    Each dataset item has `query` and `relevant_doc_ids`. `retrieval_fn(query)`
    returns chunks (each with an `id`); `generation_fn(query, chunks)` returns
    an object with an `answer`. Both are async callbacks.
    """
    p_scores, mrr_scores, faith_scores, rel_scores = [], [], [], []
    details = []

    for item in eval_dataset:
        query = item["query"]
        relevant = set(item.get("relevant_doc_ids", []))

        chunks = await retrieval_fn(query)
        retrieved_ids = [c.get("id", "") for c in chunks]

        p = precision_at_k(retrieved_ids, relevant, k)
        mrr = mean_reciprocal_rank(retrieved_ids, relevant)

        response = await generation_fn(query, chunks)
        answer = response.answer if hasattr(response, "answer") else response.get("answer", "")
        context = "\n\n".join(c.get("text", "") for c in chunks)

        faith = llm_judge_faithfulness(query, answer, context)
        rel = llm_judge_relevance(query, answer)

        p_scores.append(p)
        mrr_scores.append(mrr)
        faith_scores.append(faith["score"])
        rel_scores.append(rel["score"])

        details.append({
            "query": query,
            "precision_at_k": round(p, 4),
            "mrr": round(mrr, 4),
            "faithfulness": faith,
            "relevance": rel,
            "retrieved_ids": retrieved_ids[:k],
            "answer": answer,
        })

    def avg(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    return EvalResult(
        precision_at_k=avg(p_scores),
        mrr=avg(mrr_scores),
        faithfulness=avg(faith_scores),
        relevance=avg(rel_scores),
        details=details,
    )


if __name__ == "__main__":
    import asyncio

    # Retrieval metrics are pure math — verify the exact values from the lab.
    print("precision_at_k(['a','b','c'], {'a','c'}, 3) =",
          round(precision_at_k(["a", "b", "c"], {"a", "c"}, 3), 4), "(expect 0.6667)")
    print("precision_at_k(['a','b','c'], {'d'},   3) =",
          precision_at_k(["a", "b", "c"], {"d"}, 3), "(expect 0.0)")
    print("mean_reciprocal_rank(['a','b','c'], {'b'}) =",
          mean_reciprocal_rank(["a", "b", "c"], {"b"}), "(expect 0.5)")
    print("mean_reciprocal_rank(['a','b','c'], {'d'}) =",
          mean_reciprocal_rank(["a", "b", "c"], {"d"}), "(expect 0.0)")

    # LLM judge: an answer that contradicts the context should score low.
    bad = llm_judge_faithfulness(
        "What color is the sky?",
        "The sky is bright green at noon.",
        "The sky appears blue during the day due to Rayleigh scattering.",
    )
    print("\nfaithfulness of a contradicting answer:", bad)

    # Full mini-run with stub retrieval/generation.
    async def demo():
        dataset = [
            {"query": "What is BM25?", "relevant_doc_ids": ["doc_bm25"]},
            {"query": "What is vector search?", "relevant_doc_ids": ["doc_vec"]},
        ]

        async def retrieval_fn(query):
            if "BM25" in query:
                return [{"id": "doc_bm25", "text": "BM25 ranks by term frequency and IDF.",
                         "metadata": {"title": "BM25"}}]
            return [{"id": "doc_vec", "text": "Vector search ranks by cosine similarity of embeddings.",
                     "metadata": {"title": "Vectors"}}]

        async def generation_fn(query, chunks):
            from rag import generate_answer
            return await generate_answer(query, chunks)

        result = await run_evaluation(dataset, retrieval_fn, generation_fn, k=5)
        print("\nEVAL RESULT:")
        print(json.dumps(result.to_dict(), indent=2))

    asyncio.run(demo())
