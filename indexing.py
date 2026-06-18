"""Document indexing: chunk text, embed each chunk, upsert to Pinecone and BM25."""

import hashlib

from bm25 import bm25_index
from embeddings import get_embeddings_batch
from pinecone_index import get_index

CHUNK_SIZE = 500
OVERLAP = 100
EMBED_BATCH = 64
UPSERT_BATCH = 100  # Pinecone's per-upsert vector limit


def _chunk_id(text: str) -> str:
    """Stable id for a chunk: MD5 of its text, so re-indexing overwrites."""
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def chunk_document(text: str, chunk_size: int = CHUNK_SIZE,
                   overlap: int = OVERLAP) -> list[dict]:
    """Split text into overlapping chunks, cutting at a sentence boundary when possible."""
    chunks = []
    start = 0
    index = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk_text = text[start:end]

        # Prefer to end on a period past the chunk's halfway point.
        if end < len(text):
            last_period = chunk_text.rfind(".")
            if last_period > chunk_size * 0.5:
                chunk_text = chunk_text[: last_period + 1]
                end = start + last_period + 1

        chunk_text = chunk_text.strip()
        if chunk_text:
            chunks.append({
                "id": _chunk_id(chunk_text),
                "text": chunk_text,
                "chunk_index": index,
                "start": start,
                "end": end,
            })
            index += 1

        # Advance, leaving `overlap` chars shared with the next chunk.
        start += max(1, chunk_size - overlap)

    return chunks


def index_document(doc_id: str, title: str, text: str, enrich=None) -> dict:
    """Chunk, embed, and upsert a document to Pinecone and BM25.

    `enrich` is an optional `(chunk_text) -> text` applied before embedding;
    its output is what gets embedded and indexed. Returns indexing stats.
    """
    index = get_index()
    chunks = chunk_document(text)

    index_texts = [enrich(c["text"]) if enrich else c["text"] for c in chunks]

    embeddings = []
    for i in range(0, len(index_texts), EMBED_BATCH):
        embeddings.extend(get_embeddings_batch(index_texts[i : i + EMBED_BATCH]))

    # BM25 keys each chunk by the same id as Pinecone so hybrid search can
    # merge the two result lists.
    vectors = []
    for i, chunk in enumerate(chunks):
        vector_id = f"{doc_id}_{chunk['id']}"
        metadata = {
            "doc_id": doc_id,
            "title": title,
            "text": index_texts[i],
            "chunk_index": chunk["chunk_index"],
        }
        vectors.append({"id": vector_id, "values": embeddings[i], "metadata": metadata})
        bm25_index.add_document(vector_id, index_texts[i], metadata)

    for i in range(0, len(vectors), UPSERT_BATCH):
        index.upsert(vectors=vectors[i : i + UPSERT_BATCH])

    return {
        "doc_id": doc_id,
        "chunks_indexed": len(chunks),
        "total_chars": len(text),
    }


if __name__ == "__main__":
    sample = (
        "Hybrid search combines vector-based semantic search with keyword-based "
        "search. Vector search excels at understanding meaning and context. "
        "Keyword search is better at exact term matching and rare terms. By "
        "combining both approaches, hybrid search achieves better recall and "
        "precision than either method alone."
    )
    cs = chunk_document(sample, chunk_size=150, overlap=30)
    print(f"chunk_document -> {len(cs)} chunks")
    for c in cs:
        print(f"  [{c['chunk_index']}] ({c['start']}-{c['end']}) {c['text'][:60]}...")
    print(index_document("sample-doc", "Intro to Hybrid Search", sample))
