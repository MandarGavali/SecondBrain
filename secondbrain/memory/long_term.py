import math
import os
from datetime import datetime, timezone
from typing import List, Dict, Any

os.environ.setdefault("MEM0_TELEMETRY", "False")  # before the import: Mem0 reads it at import time

from mem0 import Memory

from secondbrain.config import settings
from secondbrain.core.logger import get_logger

logger = get_logger("memory.long_term")


def _age_days(created_at: str | None) -> float:
    try:
        return max(0.0, (datetime.now(timezone.utc) - datetime.fromisoformat(created_at)).total_seconds() / 86400)
    except (TypeError, ValueError):
        return 0.0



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
        decay = settings.memory_decay
        hits = self.memory.vector_store.search(query=query, vectors=vector, top_k=limit * 4 if decay > 0 else limit,
                                               filters={"user_id": user_id, "status": "active"})
        found = [{"id": str(h.id), "memory": h.payload.get("data", ""), "score": float(h.score),
                  "created_at": h.payload.get("created_at")} for h in hits]
        if decay > 0:  # comparison baseline: s' = s * exp(-lambda * age in days)
            for m in found:
                m["score"] *= math.exp(-decay * _age_days(m["created_at"]))
            found.sort(key=lambda m: m["score"], reverse=True)
        return {"results": found[:limit]}

    def refresh_memory(self, memory_id: str) -> None:
        """The user stated the same fact again: only its timestamp changes."""
        store = self.memory.vector_store
        store.client.set_payload(store.collection_name, points=[memory_id], wait=True,
                                 payload={"updated_at": datetime.now(timezone.utc).isoformat()})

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
