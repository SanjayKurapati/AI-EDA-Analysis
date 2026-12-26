"""Text tokenization and bounded source-labelled chunks."""
import re
from rag.settings import RAG_MAX_CHARS

def _rag_tokens(text):
    return set(re.findall(r"[^\W_]+", str(text).lower(), flags=re.UNICODE))


def _rag_chunk(header, body):
    """Split large payloads without losing text or source labels."""
    header = str(header)[:500]
    size = RAG_MAX_CHARS - len(header) - 40
    body = str(body)
    return [f"{header} [part {i // size + 1}]\n{body[i:i+size]}"
            for i in range(0, max(len(body), 1), size)]
