"""Vector, lexical and hybrid search with a local fallback."""
import numpy as np
from rag.chunks import _rag_tokens
from rag.embeddings import create_embeddings, create_query_embedding

def build_index(chunks, embedder, mode="hybrid"):
    """Store lexical and optional semantic indexes; fallback requires no API calls."""
    token_sets = [_rag_tokens(chunk) for chunk in chunks]
    vectors = None
    if embedder is not None and chunks and mode != "lexical":
        try:
            vecs = create_embeddings(chunks, embedder)
            if vecs.ndim != 2 or len(vecs) != len(chunks) or not np.isfinite(vecs).all():
                raise ValueError("Invalid embedding matrix.")
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            if np.any(norms <= 1e-12):
                raise ValueError("Zero-length embedding.")
            vectors = vecs / norms
        except Exception:
            mode = "lexical"
    else:
        mode = "lexical"
    return {"mode": mode, "vectors": vectors, "tokens": token_sets}, chunks


def retrieve(query, index, chunks, embedder, top_k=6):
    """Retrieve evidence with the agent-selected search strategy."""
    if index is None or not chunks or top_k <= 0:
        return []
    query_tokens = _rag_tokens(query)
    tokens = index["tokens"]
    lexical = np.array([len(query_tokens & t) / max(len(query_tokens), 1) for t in tokens])
    scores = lexical
    if index["vectors"] is not None and index["mode"] != "lexical" and embedder is not None:
        try:
            q = create_query_embedding(query, embedder)[0]
            norm = np.linalg.norm(q)
            if not np.isfinite(q).all() or norm <= 1e-12:
                raise ValueError("Invalid query embedding")
            semantic = index["vectors"] @ (q / norm)
            scores = semantic if index["mode"] == "semantic" else .65 * semantic + .35 * lexical
        except Exception:
            scores = lexical
    # Stable sorting means equal-score results follow source order.
    idxs = np.argsort(-scores, kind="stable")[:min(top_k, len(chunks))]
    results = [chunks[int(i)] for i in idxs]
    # Coverage is always supplied to prevent sampled rows being mistaken for a complete index.
    if chunks[0].startswith("[INDEX COVERAGE]"):
        results = [chunks[0]] + [c for c in results if c != chunks[0]]
    return results


def build_rag_context(query, index, chunks, embedder, top_k=6):
    return "\n\n---\n".join(retrieve(query, index, chunks, embedder, top_k))
