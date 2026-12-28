"""Split pages into overlapping chunks.

CHUNK_MODE=semantic (default) keeps sentences whole and ends a chunk where the topic changes, found by
the TextTiling idea: compare the vocabulary of the sentences before and after each gap and cut at the dips.
It runs locally, so it adds no model calls. CHUNK_MODE=fixed is the plain character splitter.
"""
import math
import re
from collections import Counter

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from secondbrain.config import settings
from secondbrain.core.logger import get_logger

logger = get_logger("rag.chunker")

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])|\n+")
_STOP = set("a an the and or but of to in on at for from by with as is are was were be been this that these those it "
            "its he she they we you i not no if then than so do does did has have had will would can could may shall "
            "should must which who what when where how all any each such their his her our your".split())
_WINDOW = 3       # sentences compared on each side of a gap
_MIN_FILL = 0.4   # do not end a chunk at a topic change before it is this full
_MIN_TAIL = 80    # a shorter last piece is joined to the chunk before it


def _words(text: str) -> Counter:
    return Counter(w for w in re.findall(r"[a-z0-9]{2,}", text.lower()) if w not in _STOP)


def _cosine(a: Counter, b: Counter) -> float:
    dot = sum(n * b[w] for w, n in a.items())
    norm = math.sqrt(sum(n * n for n in a.values()) * sum(n * n for n in b.values()))
    return dot / norm if norm else 0.0


def _topic_gaps(sentences: list[str]) -> set[int]:
    """Indexes i such that the topic changes between sentence i-1 and sentence i."""
    if len(sentences) < 4:
        return set()
    bags = [_words(s) for s in sentences]
    sims = {i: _cosine(sum(bags[max(0, i - _WINDOW):i], Counter()), sum(bags[i:i + _WINDOW], Counter()))
            for i in range(1, len(sentences))}
    mean = sum(sims.values()) / len(sims)
    std = math.sqrt(sum((s - mean) ** 2 for s in sims.values()) / len(sims))
    # only the lowest point of each dip: the gaps next to it already mix both topics and look low as well
    return {i for i, s in sims.items() if s < mean - 0.5 * std and s <= min(sims.get(i - 1, 1), sims.get(i + 1, 1))}


def split_semantic(text: str, size: int, overlap: int) -> list[str]:
    hard = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=0)
    sentences = [p for s in _SENTENCE_END.split(text) if s and s.strip()
                 for p in (hard.split_text(s) if len(s) > size else [s.strip()])]
    gaps = _topic_gaps(sentences)
    chunks, current, fresh = [], [], 0  # fresh: sentences in `current` that are not overlap
    for i, sentence in enumerate(sentences):
        length = len(" ".join(current))
        full = length + 1 + len(sentence) > size
        if fresh and (full or (i in gaps and length >= _MIN_FILL * size)):
            chunks.append(" ".join(current))
            tail = []
            for s in reversed(current):  # contextual overlap: carry whole sentences
                if len(" ".join([s, *tail])) > overlap:
                    break
                tail.insert(0, s)
            if len(" ".join([*tail, sentence])) > size:
                tail = []
            current, fresh = tail, 0
        current.append(sentence)
        fresh += 1
    if fresh:
        rest = " ".join(current[-fresh:])
        if chunks and len(rest) < _MIN_TAIL:
            chunks[-1] += " " + rest
        else:
            chunks.append(" ".join(current))
    return chunks


def chunk_documents(documents: list[Document]) -> list[Document]:
    """Split page Documents; every chunk keeps its page, document name and a running chunk_id."""
    size, overlap = settings.chunk_size, settings.chunk_overlap
    fixed = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    semantic = settings.chunk_mode.lower() == "semantic"
    chunks = []
    for doc in documents:
        parts = split_semantic(doc.page_content, size, overlap) if semantic else fixed.split_text(doc.page_content)
        for part in parts:
            chunks.append(Document(page_content=part, metadata={**doc.metadata, "chunk_id": f"chunk_{len(chunks)}"}))
    logger.info(f"Split into {len(chunks)} chunks.")
    return chunks
