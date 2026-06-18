"""Pinecone index setup. Returns a handle to a single vector index, creating it once."""

import os
import time

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

INDEX_NAME = "rag-lab"
DIMENSION = 256  # matches model2vec potion-base-8M output
METRIC = "cosine"

_pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
_index = None


def get_index():
    """Return the index handle, creating it on first use and polling until ready."""
    global _index
    if _index is not None:
        return _index

    existing = [idx["name"] for idx in _pc.list_indexes()]
    if INDEX_NAME not in existing:
        _pc.create_index(
            name=INDEX_NAME,
            dimension=DIMENSION,
            metric=METRIC,
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        while not _pc.describe_index(INDEX_NAME).status["ready"]:
            time.sleep(1)

    _index = _pc.Index(INDEX_NAME)
    return _index


if __name__ == "__main__":
    index = get_index()
    print(f"Index '{INDEX_NAME}' ready ({DIMENSION}-dim, {METRIC}).")
    print(index.describe_index_stats())
