"""One lazily created MongoDB handle for the application's own collections."""
import os
import threading

from secondbrain.config import settings

_client = None
_lock = threading.Lock()


def get_db():
    """Database with: documents, flagged_chunks, escalations, sessions, query_logs, memory_status."""
    global _client
    with _lock:
        if _client is None:
            from pymongo import MongoClient

            _client = MongoClient(os.getenv("MONGODB_URI", "mongodb://localhost:27017"),
                                  serverSelectionTimeoutMS=3000)
    return _client[settings.mongo_db]
