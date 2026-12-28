import os
from typing import List, Dict, Any

os.environ.setdefault("MEM0_TELEMETRY", "False")  # before the import: Mem0 reads it at import time

from mem0 import Memory

from secondbrain.config import settings
from secondbrain.core.logger import get_logger

logger = get_logger("memory.long_term")


class LongTermMemory:
    """
    Wrapper around Mem0.
    Responsible only for interacting with long-term memory.
    """

    def __init__(self):

        config = {
            "llm": {
                "provider": "gemini",
                "config": {
                    "model": settings.llm_model,
                    "api_key": os.getenv("GOOGLE_API_KEY"),
                    "temperature": 0.2,
                    "max_tokens": 2048,
                },
            },

            "embedder": {
                "provider": "gemini",
                "config": {
                    "model": settings.embedding_model,
                    "embedding_dims": settings.embedding_dim,
                    "api_key": os.getenv("GOOGLE_API_KEY"),
                },
            },

            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "url": os.getenv("QDRANT_URL", "http://localhost:6333"),
                    "api_key": os.getenv("QDRANT_API_KEY"),
                    "collection_name": settings.memories_collection,
                    "embedding_model_dims": settings.embedding_dim,
                },
            },
        }

        self.memory = Memory.from_config(config)


    def save_memory(
        self,
        user_id: str,
        messages: List[Dict[str, str]],
        metadata: Dict[str, Any] | None = None,
        infer: bool = True,
    ):
        meta = {"status": "active", **(metadata or {})}
        try:
            return self.memory.add(messages=messages, user_id=user_id, metadata=meta, infer=infer)
        except TypeError:
            # Mem0 build without the `infer` argument
            return self.memory.add(messages=messages, user_id=user_id, metadata=meta)

    def search_memory(self, user_id: str, query: str, limit: int = 5) -> dict:
        """Active memories by plain cosine similarity, so scores are comparable with tau (AAM_SIM_THRESHOLD).

        The status filter runs in Qdrant: a deprecated memory never takes the place of a current one.
        """
        from secondbrain.rag.embeddings.gemini_embeddings import get_embedding_model

        vector = get_embedding_model().embed_query(query)
        hits = self.memory.vector_store.search(query=query, vectors=vector, top_k=limit,
                                               filters={"user_id": user_id, "status": "active"})
        return {"results": [{"id": str(h.id), "memory": h.payload.get("data", ""), "score": float(h.score),
                             "created_at": h.payload.get("created_at")} for h in hits]}

    def deprecate_memory(self, memory_id: str, superseded_by: str | None) -> None:
        """Mark the stored vector itself, keeping it for the audit trail."""
        store = self.memory.vector_store
        store.client.set_payload(store.collection_name, points=[memory_id], wait=True,
                                 payload={"status": "deprecated", "superseded_by": superseded_by})

    def delete_memory(
        self,
        memory_id: str,
    ):

        return self.memory.delete(memory_id)

    def get_all_memories(
        self,
        user_id: str,
    ):

        return self.memory.get_all(
            filters={"user_id": user_id}
        )
