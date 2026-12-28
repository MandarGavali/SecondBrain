import copy
import os

os.environ.setdefault("GOOGLE_API_KEY", "test-key")
os.environ.setdefault("MONGODB_URI", "mongodb://localhost:27017")

import pytest


class _Cursor(list):
    def sort(self, key, direction=1):
        return _Cursor(sorted(self, key=lambda d: d.get(key) or "", reverse=direction < 0))

    def limit(self, n):
        return _Cursor(self[:n])


class _Result:
    def __init__(self, matched):
        self.matched_count = matched


class FakeCollection:
    """The few MongoDB operations the application uses, in memory (equality filters only)."""

    def __init__(self):
        self.rows = []

    def _match(self, flt):
        return [r for r in self.rows if all(r.get(k) == v for k, v in (flt or {}).items())]

    @staticmethod
    def _out(row):
        return {k: v for k, v in copy.deepcopy(row).items() if k != "_id"}

    def insert_one(self, doc):
        self.rows.append(copy.deepcopy(doc))

    def find(self, flt=None, projection=None):
        return _Cursor(self._out(r) for r in self._match(flt))

    def find_one(self, flt=None, projection=None):
        found = self._match(flt)
        return self._out(found[0]) if found else None

    def update_one(self, flt, update, upsert=False):
        found = self._match(flt)
        if not found and upsert:
            self.rows.append({**flt, **update.get("$setOnInsert", {})})
            found = [self.rows[-1]]
        for row in found[:1]:
            row.update(copy.deepcopy(update.get("$set", {})))
            for key, value in update.get("$push", {}).items():
                each = value["$each"] if isinstance(value, dict) and "$each" in value else [value]
                row.setdefault(key, []).extend(copy.deepcopy(each))
        return _Result(len(found[:1]))

    def update_many(self, flt, update):
        for row in self._match(flt):
            row.update(copy.deepcopy(update["$set"]))

    def delete_one(self, flt):
        for row in self._match(flt)[:1]:
            self.rows.remove(row)

    def create_index(self, *a, **kw):
        pass


class FakeDB(dict):
    def __missing__(self, name):
        self[name] = FakeCollection()
        return self[name]

    def __getattr__(self, name):
        return self[name]


@pytest.fixture(autouse=True)
def db(monkeypatch):
    """No test touches a real MongoDB, Redis, worker or Gemini."""
    from secondbrain.documents import registry, review
    from secondbrain.lomcp import cache
    from secondbrain.queues import client
    from secondbrain.rag.llm import gemini_llm
    from secondbrain.storage import mongo, sessions

    fake = FakeDB()
    for module in (mongo, registry, review, sessions):
        monkeypatch.setattr(module, "get_db", lambda: fake)
    monkeypatch.setattr(client, "worker_available", lambda: False)
    monkeypatch.setattr(gemini_llm, "get_llm", lambda *a: pytest.fail("a test tried to call Gemini"))
    monkeypatch.setattr(cache, "_get_redis", lambda: None)
    cache._local.clear()
    return fake


class WordEmbedder:
    """Deterministic embeddings: one dimension per word (hashed), so shared words mean similar vectors."""

    DIM = 256

    def __init__(self):
        self.query_calls = 0

    def _vec(self, text):
        import re
        import zlib

        v = [0.0] * self.DIM
        for w in re.findall(r"[a-z0-9]+", text.lower()):
            v[zlib.crc32(w.encode()) % self.DIM] += 1.0
        return v

    def embed_query(self, text):
        self.query_calls += 1
        return self._vec(text)

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]


@pytest.fixture
def embedder():
    return WordEmbedder()


@pytest.fixture
def qdrant(monkeypatch, embedder):
    """The real vector-store code on an in-memory Qdrant."""
    from qdrant_client import QdrantClient

    from secondbrain.documents import registry
    from secondbrain.rag import pipeline
    from secondbrain.rag.embeddings import gemini_embeddings
    from secondbrain.rag.services import retrieval_service
    from secondbrain.rag.vectorstore import qdrant_store

    mem = QdrantClient(":memory:")
    monkeypatch.setenv("EMBEDDING_DIM", str(embedder.DIM))
    monkeypatch.setattr(qdrant_store, "client", lambda: mem)
    monkeypatch.setattr(qdrant_store, "_ready", set())
    for module in (pipeline, retrieval_service, gemini_embeddings):
        monkeypatch.setattr(module, "get_embedding_model", lambda: embedder)
    return qdrant_store
