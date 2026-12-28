"""Verification stage 1: screen every chunk once, at upload.

Clear junk (too short, table of contents, mostly symbols, duplicate) is rejected. Everything else gets a
quality score Q(c) in [0, 1]; Q(c) < theta_1 (QUALITY_MIN_SCORE) is flagged for review and not indexed.
After embedding, `apply_coherence` lowers Q(c) for chunks that do not fit the rest of their document.
"""
import hashlib
import math
import re
from collections import Counter

from langchain_core.documents import Document

from secondbrain.config import settings

_DOT_LEADER = re.compile(r"\.{4,}|(?:\.\s){4,}")
_WORD = re.compile(r"^[a-z]+(?:['’-][a-z]+)*$")
_VOWEL = re.compile(r"[aeiouy]")
_COHERENCE_MIN_CHUNKS = 8  # too few chunks give no reliable picture of the document


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def alpha_ratio(text: str) -> float:
    if not text:
        return 0.0
    return sum(ch.isalpha() for ch in text) / len(text)


def word_ratio(text: str) -> float:
    """Share of tokens that look like words or plain numbers; garbled extraction scores low."""
    tokens = [t.strip(".,;:!?()[]\"'“”‘’%₹$") for t in _normalize(text).split()]
    tokens = [t for t in tokens if t]
    if not tokens:
        return 0.0
    good = sum(1 for t in tokens if (_WORD.match(t) and (len(t) <= 3 or _VOWEL.search(t)) and len(t) <= 25)
               or re.fullmatch(r"[\d.,/:-]+", t))
    return good / len(tokens)


def looks_like_toc(text: str) -> bool:
    """Table-of-contents / index lines: many dot leaders."""
    return len(_DOT_LEADER.findall(text or "")) >= 3


def score_chunk(text: str) -> float:
    norm = _normalize(text)
    length_part = min(1.0, len(norm) / 500.0)
    alpha_part = min(1.0, alpha_ratio(norm) / 0.8)
    return round(0.30 * length_part + 0.25 * alpha_part + 0.45 * word_ratio(norm), 3)


def screen_chunks(chunks: list[Document], min_chars: int | None = None,
                  min_alpha: float | None = None) -> tuple[list[Document], list[Document], dict]:
    """Returns (kept, flagged, stats)."""
    min_chars = settings.quality_min_chars if min_chars is None else min_chars
    min_alpha = settings.quality_min_alpha if min_alpha is None else min_alpha

    kept: list[Document] = []
    flagged: list[Document] = []
    reasons: Counter = Counter()
    seen: set[str] = set()

    for chunk in chunks:
        raw = chunk.page_content or ""
        norm = _normalize(raw)
        chunk.metadata["quality_score"] = score_chunk(raw)
        digest = hashlib.md5(norm.encode("utf-8")).hexdigest()
        if looks_like_toc(raw):  # before low_alpha: dot leaders always push alpha below the cut-off
            reasons["toc_like"] += 1
        elif len(norm) < min_chars:
            reasons["too_short"] += 1
            # a short sentence can still be a fact ("Library hours are 9 am to 6 pm."): let a person decide
            if len(norm.split()) >= 4 and digest not in seen:
                flagged.append(chunk)
        elif alpha_ratio(norm) < min_alpha:
            reasons["low_alpha"] += 1
        elif digest in seen:
            reasons["duplicate"] += 1
        elif chunk.metadata["quality_score"] < settings.quality_min_score:
            reasons["low_score"] += 1
            flagged.append(chunk)
        else:
            kept.append(chunk)
        seen.add(digest)

    stats = {"total": len(chunks), "kept": len(kept), "flagged": len(flagged),
             "rejected": len(chunks) - len(kept) - len(flagged), "reasons": dict(reasons)}
    return kept, flagged, stats


def filter_chunks(chunks, min_chars=None, min_alpha=None) -> tuple[list[Document], dict]:
    """(kept_chunks, stats) without the flagged list."""
    kept, _, stats = screen_chunks(chunks, min_chars, min_alpha)
    return kept, stats


def apply_coherence(chunks: list[Document], vectors: list[list[float]]) -> list[bool]:
    """Semantic part of stage 1: is the chunk consistent with its document? Updates quality_score.

    Consistency is the similarity to the document's mean vector, relative to the other chunks. It carries
    20% of Q(c), so it can tip a doubtful chunk but never remove a well-formed one on its own.
    Returns keep/flag per chunk.
    """
    if len(chunks) >= _COHERENCE_MIN_CHUNKS:
        unit = []
        for v in vectors:
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            unit.append([x / n for x in v])
        centre = [sum(col) / len(unit) for col in zip(*unit)]
        sims = [sum(a * b for a, b in zip(v, centre)) for v in unit]
        mean = sum(sims) / len(sims)
        std = math.sqrt(sum((s - mean) ** 2 for s in sims) / len(sims)) or 1e-9
        for chunk, sim in zip(chunks, sims):
            fit = max(0.0, min(1.0, (sim - (mean - 3 * std)) / (3 * std)))
            chunk.metadata["quality_score"] = round(0.8 * chunk.metadata["quality_score"] + 0.2 * fit, 3)
    return [c.metadata["quality_score"] >= settings.quality_min_score for c in chunks]
