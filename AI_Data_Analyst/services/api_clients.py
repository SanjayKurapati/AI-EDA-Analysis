"""Create and reuse API clients; imports do not make network requests."""
from functools import lru_cache
import httpx
from config import GENAI_API_KEY, BASE_URL, CHAT_MODEL, VERIFY_SSL, API_TIMEOUT


@lru_cache(maxsize=1)
def get_http_client():
    if not GENAI_API_KEY:
        raise ValueError("GENAI_API_KEY is missing. Add it to the .env file.")
    return httpx.Client(verify=VERIFY_SSL, timeout=API_TIMEOUT)


@lru_cache(maxsize=1)
def get_llm():
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(base_url=BASE_URL, model=CHAT_MODEL,
                      api_key=GENAI_API_KEY, http_client=get_http_client(),
                      temperature=0.1)


@lru_cache(maxsize=1)
def get_embedding_client():
    from openai import OpenAI
    return OpenAI(base_url=BASE_URL, api_key=GENAI_API_KEY,
                  http_client=get_http_client())
