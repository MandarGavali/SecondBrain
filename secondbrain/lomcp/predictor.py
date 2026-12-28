"""P2: LO-MCP. Predict the few tools a query needs and expose only their cached schemas.

A tool is chosen if its similarity to the query is >= theta_t and close to the best one (top-k, k <= 3); document
search is always included. If the agent still misses a tool it calls `request_tools` and gets the full manifest once.
"""
import hashlib
import math

from secondbrain.config import settings
from secondbrain.core.logger import get_logger
from secondbrain.lomcp import cache
from secondbrain.lomcp.specs import embedding_text, schema_tokens, spec_hash, tool_schema

logger = get_logger("lomcp.predictor")


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def select_names(
    scores: dict[str, float],
    top_k: int,
    margin: float,
    min_sim: float,
    always_include: list[str],
) -> list[str]:
    """Pick tools close to the best score, always keep core tools, never return an empty set."""
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best = ranked[0][1] if ranked else 0.0
    chosen = [n for n, s in ranked if s >= min_sim and s >= best - margin][:top_k]
    for name in always_include:
        if name in scores and name not in chosen:
            chosen.append(name)
    if not chosen:  # fail safe: expose everything
        chosen = [n for n, _ in ranked]
    return chosen


class ToolIndex:
    """Tool manifest (schema + description vector per tool), kept in Redis and embedded only when a tool changes."""

    def __init__(self, tools, embedder=None):
        self.tools = list(tools)
        self._embedder = embedder
        self._key: str | None = None

    @property
    def embedder(self):
        if self._embedder is None:
            from secondbrain.rag.embeddings.gemini_embeddings import get_embedding_model

            self._embedder = get_embedding_model()
        return self._embedder

    def _manifest_key(self) -> str:
        """Derived from every tool's spec and the embedding model, so any change makes a new manifest."""
        if self._key is None:
            digests = [spec_hash(t.name, embedding_text(t), tool_schema(t)) for t in self.tools]
            model = f"{settings.embedding_model}/{settings.embedding_dim}"
            self._key = "lomcp:manifest:" + hashlib.sha1("|".join([model, *digests]).encode()).hexdigest()[:16]
        return self._key

    def build(self) -> dict[str, dict]:
        vectors = self.embedder.embed_documents([embedding_text(t) for t in self.tools])
        manifest = {}
        for tool, vec in zip(self.tools, vectors):
            schema = tool_schema(tool)
            manifest[tool.name] = {"schema": schema, "vec": vec, "tokens": schema_tokens(schema)}
        cache.set_json(self._manifest_key(), manifest)
        return manifest

    @property
    def entries(self) -> dict[str, dict]:
        return cache.get_json(self._manifest_key()) or self.build()

    def schemas(self, names) -> list[dict]:
        entries = self.entries
        return [entries[n]["schema"] for n in names if n in entries]

    def predict(self, query: str) -> dict:
        entries = self.entries
        qvec = self.embedder.embed_query(query)
        scores = {n: cosine(qvec, e["vec"]) for n, e in entries.items()}
        always = [n.strip() for n in settings.lomcp_always_include.split(",") if n.strip()]
        names = select_names(
            scores, settings.lomcp_top_k, settings.lomcp_margin, settings.lomcp_min_sim, always
        )
        return {
            "names": names,
            "best": max(scores, key=scores.get) if scores else None,
            "scores": {n: round(s, 4) for n, s in scores.items()},
            "tokens_full": sum(e["tokens"] for e in entries.values()),
            "tokens_selected": sum(entries[n]["tokens"] for n in names),
        }


_index: ToolIndex | None = None


def get_index() -> ToolIndex:
    global _index
    if _index is None:
        from secondbrain.agent.tools import get_tools

        _index = ToolIndex(get_tools())
    return _index


def predict_tools(query: str) -> dict:
    return get_index().predict(query)
