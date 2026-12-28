"""Small local cross-encoder (ms-marco-MiniLM-L-6-v2, quantised ONNX, runs on the CPU).

Used once per chunk at upload to rate how well the chunk agrees with its source page. The files are not in git:
    python -m secondbrain.rag.processors.cross_encoder        downloads them (24 MB) into models/
Without them the quality filter falls back to its text-only score. Only the standard library is imported at the
top, because the Docker build runs this file on its own.
"""
import hashlib
import os
import re
import sys
import urllib.request
from functools import lru_cache
from pathlib import Path

NAME = "ms-marco-MiniLM-L-6-v2"
REVISION = "a09144355adeed5f58c8ed011d209bf8ee5a1fec"
FILES = {  # local name: (path in the repository, sha256)
    "model_quantized.onnx": ("onnx/model_quantized.onnx",
                             "e9d8ebf845c413e981c175bfe49a3bfa9b3dcce2a3ba54875ee5df5a58639fbe"),
    "tokenizer.json": ("tokenizer.json", "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"),
}
_CONTEXT = 350  # characters of the page kept on each side of the chunk
_BATCH = 8


def model_dir() -> Path:
    return Path(os.getenv("CROSS_ENCODER_DIR") or Path(__file__).resolve().parents[3] / "models" / NAME)


def download(target: Path | None = None) -> Path:
    """Fetch the pinned files and check their hashes."""
    target = Path(target or model_dir())
    target.mkdir(parents=True, exist_ok=True)
    for name, (remote, digest) in FILES.items():
        path = target / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        url = f"https://huggingface.co/Xenova/{NAME}/resolve/{REVISION}/{remote}"
        with urllib.request.urlopen(url, timeout=120) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise RuntimeError(f"{name}: the downloaded file does not have the expected content")
        path.write_bytes(data)
    return target


@lru_cache(maxsize=1)
def _load():
    import onnxruntime as ort
    from tokenizers import Tokenizer

    folder = model_dir()
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_truncation(384)
    tokenizer.enable_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = max(1, min(4, (os.cpu_count() or 2) // 2))  # leave room for the API
    options.enable_cpu_mem_arena = False  # give memory back after each batch: the target machine has 8 GB
    session = ort.InferenceSession(str(folder / "model_quantized.onnx"), options, providers=["CPUExecutionProvider"])
    return tokenizer, session


def problem() -> str | None:
    """Why the model cannot be used right now, or None if it is ready."""
    if not all((model_dir() / f).exists() for f in FILES):
        return "its files are missing, run: python -m secondbrain.rag.processors.cross_encoder"
    try:
        _load()
        return None
    except Exception as e:
        return f"it could not be loaded ({type(e).__name__}: {str(e)[:120]})"


def available() -> bool:
    return problem() is None


def score_pairs(pairs: list[tuple[str, str]]) -> list[float]:
    """Relevance in [0, 1] of each (text, passage) pair."""
    import numpy as np

    tokenizer, session = _load()
    out: list[float] = []
    for i in range(0, len(pairs), _BATCH):
        enc = tokenizer.encode_batch(pairs[i:i + _BATCH])
        logits = session.run(None, {
            "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
            "token_type_ids": np.array([e.type_ids for e in enc], dtype=np.int64),
        })[0][:, 0]
        out += [float(x) for x in 1.0 / (1.0 + np.exp(-logits))]
    return out


def _probes(chunk: str) -> list[str]:
    """First, middle and last sentence: the model expects a short text on the left side."""
    parts = [p[:220] for p in re.split(r"(?<=[.!?;:])\s+", chunk) if len(p) > 15] or [chunk[:220]]
    return [parts[i] for i in sorted({0, len(parts) // 2, len(parts) - 1})]


def _window(chunk: str, page: str) -> str:
    """The part of the page around the chunk; a whole page would be cut off before the chunk appears."""
    page, chunk = " ".join(page.split()), " ".join(chunk.split())  # line breaks differ between the two
    at = max(0, page.find(chunk[:60]))
    return page[max(0, at - _CONTEXT):at + len(chunk) + _CONTEXT]


def page_agreement(items: list[tuple[str, str]]) -> list[float]:
    """s_ce(c, P_c) for each (chunk, page): mean score of the chunk's probe sentences against its place on the page."""
    pairs, owner = [], []
    for k, (chunk, page) in enumerate(items):
        window = _window(chunk, page)
        for probe in _probes(chunk):
            pairs.append((probe, window))
            owner.append(k)
    totals, counts = [0.0] * len(items), [0] * len(items)
    for k, score in zip(owner, score_pairs(pairs)):
        totals[k] += score
        counts[k] += 1
    return [t / c for t, c in zip(totals, counts)]


if __name__ == "__main__":
    print(f"Ready: {download(Path(sys.argv[1]) if len(sys.argv) > 1 else None)}")
