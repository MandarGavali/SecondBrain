"""Verification stage 1: screen every chunk once, at upload.

Clear junk (table of contents, mostly symbols, duplicate) is rejected. Every other chunk gets
    Q(c) = alpha * s_ce(c, P_c) + (1 - alpha) * h(c)
s_ce: cross-encoder agreement of the chunk with its source page (cross_encoder.py).
h(c): 1 if the length is within bounds, times rho(c), the share of characters in ordinary words, numbers and
punctuation. Chunks with Q(c) < theta_1 are flagged for review and not indexed.
Garbled text is part of its own page, so the cross-encoder alone rates it well; rho(c) therefore also has a
minimum of its own (QUALITY_MIN_TEXT).
"""
import hashlib
import re
from collections import Counter

from langchain_core.documents import Document

from secondbrain.config import settings
from secondbrain.core.logger import get_logger

logger = get_logger("rag.quality")

_DOT_LEADER = re.compile(r"\.{4,}|(?:\.\s){4,}")
_WORD = re.compile(r"^[a-z]+(?:['’-][a-z]+)*$")
_VOWEL = re.compile(r"[aeiouy]")


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def alpha_ratio(text: str) -> float:
    if not text:
        return 0.0
    return sum(ch.isalpha() for ch in text) / len(text)


def _ordinary(token: str) -> bool:
    """Looks like a word or a plain number; garbled extraction ("pr#ss", "zzkr") does not."""
    t = token.strip(".,;:!?()[]\"'“”‘’%₹$").lower()
    if not t:
        return True  # punctuation only
    if re.fullmatch(r"[\d.,/:-]+", t):
        return True
    return bool(_WORD.match(t)) and len(t) <= 25 and (len(t) <= 3 or bool(_VOWEL.search(t)))


def text_ratio(text: str) -> float:
    """rho(c): share of the characters that belong to ordinary words, numbers and punctuation."""
    tokens = (text or "").split()
    total = sum(map(len, tokens))
    return sum(len(t) for t in tokens if _ordinary(t)) / total if total else 0.0


def looks_like_toc(text: str) -> bool:
    """Table-of-contents / index lines: many dot leaders."""
    return len(_DOT_LEADER.findall(text or "")) >= 3


def heuristic_h(text: str) -> float:
    """h(c): length check times rho(c)."""
    n = len(_normalize(text))
    return text_ratio(text) if settings.quality_min_chars <= n <= 2 * settings.chunk_size else 0.0


def quality_scores(chunks: list[Document], pages: dict[int, str] | None) -> list[float]:
    """Q(c) per chunk. `pages`: page_index -> page text. Without the cross-encoder Q(c) = h(c)."""
    h = [heuristic_h(c.page_content) for c in chunks]
    if not chunks or not pages or not settings.cross_encoder:
        return [round(x, 3) for x in h]
    from secondbrain.rag.processors import cross_encoder

    if reason := cross_encoder.problem():
        logger.warning(f"Cross-encoder not used, chunks get the text score only: {reason}")
        return [round(x, 3) for x in h]
    s_ce = cross_encoder.page_agreement(
        [(c.page_content, pages.get(c.metadata.get("page_index"), c.page_content)) for c in chunks])
    alpha = settings.quality_alpha
    return [round(alpha * s + (1 - alpha) * x, 3) for s, x in zip(s_ce, h)]


def screen_chunks(chunks: list[Document], pages: dict[int, str] | None = None, min_chars: int | None = None,
                  min_alpha: float | None = None) -> tuple[list[Document], list[Document], dict]:
    """Returns (kept, flagged, stats)."""
    min_chars = settings.quality_min_chars if min_chars is None else min_chars
    min_alpha = settings.quality_min_alpha if min_alpha is None else min_alpha

    kept: list[Document] = []
    flagged: list[Document] = []
    candidates: list[Document] = []
    reasons: Counter = Counter()
    seen: set[str] = set()

    for chunk in chunks:
        raw = chunk.page_content or ""
        norm = _normalize(raw)
        digest = hashlib.md5(norm.encode("utf-8")).hexdigest()
        if looks_like_toc(raw):  # before low_alpha: dot leaders always push alpha below the cut-off
            reasons["toc_like"] += 1
        elif len(norm) < min_chars:
            reasons["too_short"] += 1
            # a short sentence can still be a fact ("Library hours are 9 am to 6 pm."): let a person decide
            if len(norm.split()) >= 4 and digest not in seen:
                chunk.metadata["quality_score"] = 0.0  # h(c) = 0 below the length bound
                flagged.append(chunk)
        elif alpha_ratio(norm) < min_alpha:
            reasons["low_alpha"] += 1
        elif digest in seen:
            reasons["duplicate"] += 1
        else:
            candidates.append(chunk)
        seen.add(digest)

    for chunk, q in zip(candidates, quality_scores(candidates, pages)):
        chunk.metadata["quality_score"] = q
        if text_ratio(chunk.page_content) < settings.quality_min_text:
            reasons["garbled"] += 1
            flagged.append(chunk)
        elif q < settings.quality_min_score:
            reasons["low_score"] += 1
            flagged.append(chunk)
        else:
            kept.append(chunk)

    stats = {"total": len(chunks), "kept": len(kept), "flagged": len(flagged),
             "rejected": len(chunks) - len(kept) - len(flagged), "reasons": dict(reasons)}
    return kept, flagged, stats


def filter_chunks(chunks, min_chars=None, min_alpha=None) -> tuple[list[Document], dict]:
    """(kept_chunks, stats) without the flagged list."""
    kept, _, stats = screen_chunks(chunks, None, min_chars, min_alpha)
    return kept, stats
