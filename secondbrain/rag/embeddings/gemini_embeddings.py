import os
import time
from collections import deque
from functools import lru_cache

from langchain_core.embeddings import Embeddings

from secondbrain.config import settings
from secondbrain.core.logger import get_logger

logger = get_logger("rag.embeddings")

_BATCH = 50
_WINDOW_S = 61.0  # a request counts against the per-minute limit for 60 s


class GeminiEmbeddings(Embeddings):
    """Gemini embeddings with a query cache.

    One question is compared with documents, memories and tools; the cache makes that a single API call.
    """

    def __init__(self, client):
        self._client = client
        self._sent = deque(maxlen=20)  # when the last batches were accepted
        self.embed_query = lru_cache(maxsize=512)(self._embed_query)

    def _embed_query(self, text: str) -> list[float]:
        try:
            return self._client.embed_query(text)
        except Exception as e:  # a user is waiting: retry once after a short pause
            logger.warning(f"Embedding failed ({type(e).__name__}); retrying once")
            time.sleep(settings.llm_retry_backoff_s)
            return self._client.embed_query(text)

    def embed_query(self, text: str) -> list[float]:  # replaced by the cached version in __init__
        return self._embed_query(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        from secondbrain.rag.llm.gemini_llm import execute_with_retry

        vectors = []
        for i in range(0, len(texts), _BATCH):  # waits out per-minute limits: this runs in the worker
            vectors += execute_with_retry(self._client.embed_documents, texts[i:i + _BATCH], free_at=self._free_at)
            self._sent.append(time.monotonic())
        return vectors

    def _free_at(self) -> float | None:
        """When the oldest batch that still counts stops counting."""
        now = time.monotonic()
        return next((t + _WINDOW_S for t in self._sent if t + _WINDOW_S > now), None)


@lru_cache(maxsize=4)
def _build(model: str, dim: int, api_key: str) -> GeminiEmbeddings:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GeminiEmbeddings(GoogleGenerativeAIEmbeddings(model=model, google_api_key=api_key,
                                                         output_dimensionality=dim))


def get_embedding_model() -> GeminiEmbeddings:
    google_api_key = os.getenv("GOOGLE_API_KEY")
    if not google_api_key:
        raise ValueError("GOOGLE_API_KEY not found. Check your .env file.")
    return _build(settings.embedding_model, settings.embedding_dim, google_api_key)
