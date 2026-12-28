"""Second router variant: a small classifier trained on question embeddings, in the style of Adaptive-RAG.

The Gemini embedding model stays fixed; only a softmax layer on top is trained (`python -m eval.router train`).
The question is embedded for retrieval anyway, so this router adds no model call.
"""
import json
from functools import lru_cache
from pathlib import Path

from secondbrain.config import settings
from secondbrain.core.logger import get_logger

logger = get_logger("routing.encoder")

HEAD = Path(__file__).with_name("encoder_head.json")


def train_head(vectors, labels: list[int], l2: float = 1e-3, steps: int = 600, rate: float = 2.0):
    """Softmax regression by gradient descent. Returns (weights 3 x d, bias 3)."""
    import numpy as np

    x = np.asarray(vectors, dtype=float)
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    y = np.eye(3)[labels]
    w, b = np.zeros((3, x.shape[1])), np.zeros(3)
    for _ in range(steps):
        z = x @ w.T + b
        p = np.exp(z - z.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        err = (p - y) / len(x)
        w -= rate * (err.T @ x + l2 * w)
        b -= rate * err.sum(axis=0)
    return w, b


def calibrate(vectors, labels: list[int], folds: int = 5) -> float:
    """Factor for the logits that makes the probabilities honest, chosen by cross-validation on the training
    questions. The cumulative-risk rule needs probabilities that mean what they say, not only the right ranking."""
    import numpy as np

    held_out = []
    for k in range(folds):
        part = [i for i in range(len(labels)) if i % folds != k]
        w, b = train_head([vectors[i] for i in part], [labels[i] for i in part])
        for i in range(k, len(labels), folds):
            v = np.asarray(vectors[i], dtype=float)
            held_out.append((w @ (v / np.linalg.norm(v)) + b, labels[i]))

    def loss(factor):
        total = 0.0
        for z, y in held_out:
            z = factor * z
            total += np.log(np.exp(z - z.max()).sum()) + z.max() - z[y]
        return total

    return min((0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 15), key=loss)


def probabilities(vector, w, b) -> tuple[float, float, float]:
    import numpy as np

    v = np.asarray(vector, dtype=float)
    z = np.asarray(w) @ (v / np.linalg.norm(v)) + np.asarray(b)
    p = np.exp(z - z.max())
    return tuple(float(q) for q in p / p.sum())


@lru_cache(maxsize=1)
def _head() -> dict:
    return json.loads(HEAD.read_text(encoding="utf-8"))


def encoder_probabilities(query: str) -> tuple[float, float, float] | None:
    """None (-> complex) if the classifier is missing or was trained for another embedding model."""
    try:
        head = _head()
        if (head["model"], head["dim"]) != (settings.embedding_model, settings.embedding_dim):
            raise ValueError("trained for another embedding model; run eval.router train")
        from secondbrain.rag.embeddings.gemini_embeddings import get_embedding_model

        return probabilities(get_embedding_model().embed_query(query), head["w"], head["b"])
    except Exception as e:
        logger.warning(f"Encoder router unavailable: {type(e).__name__}: {str(e)[:120]}")
        return None
