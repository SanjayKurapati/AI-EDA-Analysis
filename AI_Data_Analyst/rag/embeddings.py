"""Batch and query embeddings using the supplied TCS client."""
import numpy as np
from config import EMBEDDING_MODEL
from rag.settings import RAG_BATCH_CHARS, RAG_MAX_CHARS, RAG_BATCH_ITEMS

def create_embeddings(texts, embedder, max_chars=RAG_BATCH_CHARS):
    """Batch embeddings, preserving exactly one vector per indexed chunk."""
    if not texts:
        return np.empty((0, 0), dtype="float32")
    vectors = []
    batch, chars = [], 0

    def flush():
        if not batch:
            return
        result = embedder.embeddings.create(
            model=EMBEDDING_MODEL, input=batch
        )
        data = sorted(result.data, key=lambda item: item.index)
        if [item.index for item in data] != list(range(len(batch))):
            raise ValueError("Embedding response does not match the input batch.")
        vectors.extend(item.embedding for item in data)

    for value in texts:
        value = str(value)
        if len(value) > RAG_MAX_CHARS:
            raise ValueError("Chunk exceeds embedding size limit.")
        if batch and (len(batch) >= RAG_BATCH_ITEMS or chars + len(value) > max_chars):
            flush()
            batch, chars = [], 0
        batch.append(value)
        chars += len(value)
    flush()
    return np.asarray(vectors, dtype="float32")


def create_query_embedding(question, embedder):
    result = embedder.embeddings.create(
        model=EMBEDDING_MODEL, input=[str(question)[:RAG_MAX_CHARS]]
    )
    return np.asarray(result.data[0].embedding, dtype="float32").reshape(1, -1)
