"""Qdrant `documents` collection: chunk vectors + payload {page_content, metadata{doc_id, page_label, status, ...}}."""
import os
import uuid
from functools import lru_cache

from langchain_core.documents import Document

from secondbrain.config import settings
from secondbrain.core.logger import get_logger

logger = get_logger("rag.vectorstore")

QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
_ready: set[str] = set()


@lru_cache(maxsize=1)
def client():
    from qdrant_client import QdrantClient

    return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=15)


def collection_exists() -> bool:
    """False before the first upload."""
    return client().collection_exists(settings.documents_collection)


def _ensure_collection() -> str:
    from qdrant_client import models as q

    name = settings.documents_collection
    if name in _ready:
        return name
    if not client().collection_exists(name):
        try:
            client().create_collection(
                name, vectors_config=q.VectorParams(size=settings.embedding_dim, distance=q.Distance.COSINE))
        except Exception:  # another worker created it in the meantime
            if not client().collection_exists(name):
                raise
        for field in ("metadata.doc_id", "metadata.status"):
            client().create_payload_index(name, field, q.PayloadSchemaType.KEYWORD)
    _ready.add(name)
    return name


def _filter(**metadata):
    from qdrant_client import models as q

    return q.Filter(must=[q.FieldCondition(key=f"metadata.{k}", match=q.MatchValue(value=v))
                          for k, v in metadata.items()])


def upsert_chunks(chunks: list[Document], vectors: list[list[float]]) -> None:
    """Ids are derived from (doc_id, chunk_id), so repeating an interrupted job does not duplicate chunks."""
    from qdrant_client import models as q

    name = _ensure_collection()
    points = [q.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{c.metadata['doc_id']}/{c.metadata['chunk_id']}")),
                            vector=v, payload={"page_content": c.page_content,
                                               "metadata": {**c.metadata, "status": "active"}})
              for c, v in zip(chunks, vectors)]
    for i in range(0, len(points), 100):
        client().upsert(name, points[i:i + 100], wait=True)


def _to_document(payload: dict) -> Document:
    return Document(page_content=payload.get("page_content", ""), metadata=payload.get("metadata") or {})


def search_chunks(vector: list[float], k: int) -> list[tuple[Document, float]]:
    """Top-k active chunks with cosine similarity; deprecated documents are never returned."""
    if not collection_exists():
        return []
    hits = client().query_points(settings.documents_collection, query=vector, limit=k, with_payload=True,
                                 query_filter=_filter(status="active")).points
    return [(_to_document(h.payload), float(h.score)) for h in hits]


def page_chunks(doc_id: str, page: str) -> list[Document]:
    """The indexed text of one page, for the citation viewer."""
    if not collection_exists():
        return []
    records, _ = client().scroll(settings.documents_collection, limit=200, with_payload=True, with_vectors=False,
                                 scroll_filter=_filter(doc_id=doc_id, page_label=str(page)))
    docs = [_to_document(r.payload) for r in records]
    return sorted(docs, key=lambda d: int(str(d.metadata.get("chunk_id", "0")).split("_")[-1]))


def set_document_status(doc_id: str, status: str) -> None:
    if collection_exists():
        client().set_payload(settings.documents_collection, payload={"status": status}, key="metadata",
                             points=_filter(doc_id=doc_id), wait=True)
