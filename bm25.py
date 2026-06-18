"""In-memory BM25 keyword index: scores documents by query-term frequency and rarity."""

import math
import re

_STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to",
    "for", "of", "and", "or", "but", "not", "with", "this", "that", "it",
}


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1  # term-frequency saturation
        self.b = b    # document-length normalization

        self.documents: dict[str, dict] = {}   # doc_id -> {text, tokens, tf, metadata}
        self.doc_lengths: dict[str, int] = {}  # doc_id -> token count
        self.avg_doc_length: float = 0.0
        self.df: dict[str, int] = {}           # term -> number of docs containing it
        self.total_docs: int = 0

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """Lowercase, extract [a-z0-9]+ tokens, drop stop words."""
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        return [t for t in tokens if t not in _STOP_WORDS]

    def add_document(self, doc_id: str, text: str, metadata: dict) -> None:
        """Tokenize and register a document; update df and average length."""
        tokens = self.tokenize(text)

        tf: dict[str, int] = {}
        for token in tokens:
            tf[token] = tf.get(token, 0) + 1

        self.documents[doc_id] = {
            "text": text,
            "tokens": tokens,
            "tf": tf,
            "metadata": metadata,
        }
        self.doc_lengths[doc_id] = len(tokens)

        # df counts documents, so bump once per unique term.
        for term in tf:
            self.df[term] = self.df.get(term, 0) + 1

        self.total_docs = len(self.documents)
        if self.total_docs:
            self.avg_doc_length = sum(self.doc_lengths.values()) / self.total_docs

    def search(self, query: str, limit: int = 10) -> list[dict]:
        """Score documents by BM25 over the query terms; return the top `limit`."""
        query_tokens = self.tokenize(query)
        scores: dict[str, float] = {}

        for term in query_tokens:
            if term not in self.df:
                continue

            df = self.df[term]
            idf = math.log((self.total_docs - df + 0.5) / (df + 0.5) + 1)

            for doc_id, doc in self.documents.items():
                tf = doc["tf"].get(term, 0)
                if tf == 0:
                    continue
                doc_len = self.doc_lengths[doc_id]
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (
                    1 - self.b + self.b * doc_len / self.avg_doc_length
                )
                scores[doc_id] = scores.get(doc_id, 0.0) + idf * (numerator / denominator)

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        results = []
        for doc_id, score in ranked[:limit]:
            doc = self.documents[doc_id]
            results.append({
                "id": doc_id,
                "text": doc["text"],
                "metadata": doc["metadata"],
                "score": score,
            })
        return results


# Process-wide index shared by the indexing pipeline and the search layer.
bm25_index = BM25Index()


if __name__ == "__main__":
    idx = BM25Index()
    idx.add_document("d1", "Pinecone is a managed vector database for embeddings.", {"title": "Pinecone"})
    idx.add_document("d2", "BM25 ranks documents by keyword relevance and term frequency.", {"title": "BM25"})
    idx.add_document("d3", "Cosine similarity compares the direction of two vectors.", {"title": "Cosine"})

    print("query 'keyword frequency':")
    for r in idx.search("keyword frequency"):
        print(f"  {r['id']} ({r['metadata']['title']}) score={r['score']:.4f}")

    print("query 'banana' (in no document):", idx.search("banana"))
