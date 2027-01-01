"""Calibrates the thresholds of the IEEE paper's Table III: chosen on development data, checked on separate test data.

    python -m eval.thresholds answer out/manuals/results.jsonl [questions]   theta_2             no Gemini calls
    python -m eval.thresholds router                                         epsilon             up to 95 model calls
    python -m eval.thresholds tools                                          k, theta_t, delta   about 80 embeddings
    python -m eval.thresholds memory                                         tau                 80 embeddings
    python -m eval.thresholds chunks <folder with documents>                 theta_1             no Gemini calls

Rule: the best value on the development data; if several are equally good, the one closest to the current setting. The
result is only printed: set a new value in .env. The weights w1 to w3 and alpha stay as given, and theta_1 and theta_2
are calibrated for them.
"""
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

QUESTIONS = "eval/data/manual_queries.jsonl"


def grid(low: float, high: float, step: float = 0.05) -> list[float]:
    return [round(low + i * step, 2) for i in range(round((high - low) / step) + 1)]


def choose(values, current, score):
    """The value with the best score; a tie goes to the one closest to the current setting."""
    def distance(v):
        pairs = zip(v, current) if isinstance(v, tuple) else [(v, current)]
        return sum(abs(a - b) / (abs(b) or 1) for a, b in pairs)
    scores = {v: score(v) for v in values}
    best = max(scores.values())
    return min((v for v in values if scores[v] == best), key=distance)


def show(name: str, current, chosen, describe) -> None:
    """describe(value) -> columns for the development and the test data."""
    from eval.report import to_markdown

    settings = [("current", current)] + ([("chosen", chosen)] if chosen != current else [])
    print(to_markdown([{"setting": label, name: str(v), **describe(v)} for label, v in settings]))
    print(f"{name}: keep {current}" if chosen == current else f"{name}: change {current} to {chosen}")


def _rows(path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


# ------------------------------------------------------------------ theta_2: deliver or withhold an answer
def answer_items(rows: list[dict], split: dict[str, str], wanted: str) -> list[tuple[float, bool, bool]]:
    """(confidence, may be delivered, is right) per question; small talk and disturbed answers are left out."""
    from eval.sweep import is_correct

    out = []
    for r in rows:
        if split.get(r["id"]) != wanted or r.get("error") or r.get("confidence_score") is None:
            continue
        answerable = r.get("answerable", True)
        if answerable and not r.get("gold"):
            continue
        right = answerable and is_correct(r.get("draft_answer") or r["answer"], r["gold"])
        out.append((r["confidence_score"], r.get("grounded") is not False, right))
    return out


def answer_scores(items, theta: float) -> dict:
    delivered = [right for c, allowed, right in items if allowed and c >= theta]
    decisions = [(allowed and c >= theta) == right for c, allowed, right in items]
    return {"right decisions": sum(decisions) / len(items), "coverage": len(delivered) / len(items),
            "wrong answers delivered": delivered.count(False)}


def answer(results: str, questions: str = QUESTIONS, config: str = "full") -> float:
    from secondbrain.config import settings

    split = {q["id"]: q.get("split") for q in _rows(questions)}
    rows = [r for r in _rows(results) if r["config"] == config]
    dev, test = answer_items(rows, split, "dev"), answer_items(rows, split, "test")
    if not dev or not test:
        sys.exit("No scored answers for the development or the test questions.")
    print(f"{len(dev)} development and {len(test)} test questions")
    best = choose(grid(0.30, 0.90), settings.conf_accept, lambda t: answer_scores(dev, t)["right decisions"])
    show("theta_2", settings.conf_accept, best, lambda t: {
        **{f"dev: {k}": v for k, v in answer_scores(dev, t).items()},
        **{f"test: {k}": v for k, v in answer_scores(test, t).items()}})
    return best


# ------------------------------------------------------------------ epsilon: tolerated risk of under-routing
def router(cache: str = "out/router_probs.jsonl") -> float:
    """Model answers are saved, so a run stopped by the daily limit continues where it ended."""
    from eval.pace import pace
    from eval.router import load, routing_errors
    from secondbrain.config import settings
    from secondbrain.routing.classifier import LEVELS, classify_query, heuristic_classify

    os.environ["ROUTER_MODE"] = "hybrid"
    path = Path(cache)
    path.parent.mkdir(parents=True, exist_ok=True)
    known = {r["query"]: r["probs"] for r in _rows(path)} if path.exists() else {}

    def errors(split):
        rows, probs = load(split), []
        for r in rows:
            q = r["query"]
            if heuristic_classify(q)[0] is None and q not in known:
                pace()
                result = classify_query(q)
                if result["method"] == "fallback":  # would count as "complex" and distort the choice
                    sys.exit("Gemini did not answer. Start the same command again to continue.")
                known[q] = result["probs"]
                with open(path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"query": q, "probs": result["probs"]}, ensure_ascii=False) + "\n")
            probs.append(known.get(q) or classify_query(q)["probs"])
        gold = [LEVELS.index(r["label"]) for r in rows]
        return lambda e: {k: v for k, v in routing_errors(probs, gold, e).items() if k != "epsilon"}

    dev = errors("train")
    # eq. (3) promises at most epsilon under-routing, so a value that breaks this on the development data is out
    best = choose([0.0, 0.05, 0.10, 0.15, 0.20, 0.30], settings.router_epsilon,
                  lambda e: dev(e)["accuracy"] if dev(e)["under-routed"] <= e else -1.0)
    test = errors("test")
    show("epsilon", settings.router_epsilon, best, lambda e: {
        **{f"dev: {k}": v for k, v in dev(e).items()}, **{f"test: {k}": v for k, v in test(e).items()}})
    return best


# ------------------------------------------------------------------ k, theta_t, delta: tools shown to the model
def tools() -> tuple:
    from eval.lomcp_scaling import DEV_PROBES, PROBES, registry
    from secondbrain.config import settings
    from secondbrain.lomcp.predictor import ToolIndex, select_names

    index = ToolIndex(registry())
    always = [n.strip() for n in settings.lomcp_always_include.split(",") if n.strip()]
    tokens = {name: e["tokens"] for name, e in index.entries.items()}
    dev = [(index.predict(q)["scores"], expected) for q, expected in DEV_PROBES]
    test = [(index.predict(q)["scores"], expected) for q, expected in PROBES]

    def scores(probes, value):
        k, theta, delta = value
        picked = [(select_names(s, k, delta, theta, always), expected) for s, expected in probes]
        return {"recall": sum(e in names for names, e in picked) / len(picked),
                "schema tokens": round(sum(tokens[n] for names, _ in picked for n in names) / len(picked))}

    current = (settings.lomcp_top_k, settings.lomcp_min_sim, settings.lomcp_margin)
    values = [(k, t, d) for k in (1, 2, 3) for t in grid(0.25, 0.55) for d in (0.02, 0.05, 0.08, 0.10)]
    # never miss the tool first, then the fewest tokens
    best = choose(values, current, lambda v: (scores(dev, v)["recall"], -scores(dev, v)["schema tokens"]))
    show("k, theta_t, delta", current, best, lambda v: {
        **{f"dev: {k}": x for k, x in scores(dev, v).items()}, **{f"test: {k}": x for k, x in scores(test, v).items()}})
    return best


# ------------------------------------------------------------------ tau: stored facts that the judge compares
def memory() -> float:
    from secondbrain.config import settings
    from secondbrain.lomcp.predictor import cosine
    from secondbrain.rag.embeddings.gemini_embeddings import get_embedding_model

    model = get_embedding_model()

    def similarities(path):
        pairs = _rows(path)
        a, b = (model.embed_documents([p[side] for p in pairs]) for side in ("stored", "new"))
        return [(cosine(x, y), p["label"] != "UNRELATED") for x, y, p in zip(a, b, pairs)]

    def scores(items, tau):
        return {"related facts found": sum(s >= tau for s, related in items if related) / sum(r for _, r in items),
                "needless comparisons": sum(s >= tau for s, related in items if not related)}

    dev, test = similarities("eval/data/memory_pairs_dev.jsonl"), similarities("eval/data/memory_pairs.jsonl")
    # a missed pair leaves an outdated fact active; a needless comparison only costs a background model call
    best = choose(grid(0.50, 0.95), settings.aam_sim_threshold,
                  lambda t: (scores(dev, t)["related facts found"], -scores(dev, t)["needless comparisons"]))
    show("tau", settings.aam_sim_threshold, best, lambda t: {
        **{f"dev: {k}": v for k, v in scores(dev, t).items()}, **{f"test: {k}": v for k, v in scores(test, t).items()}})
    return best


# ------------------------------------------------------------------ theta_1: chunks kept at upload
def garble(text: str, share: float, seed: int = 0) -> str:
    """Simulates a bad scan: a share of the letters is misread."""
    rnd = random.Random(seed)
    return "".join(rnd.choice("#@~^|0159xqzk") if c.isalpha() and rnd.random() < share else c for c in text)


def chunks(folder: str) -> float:
    """Every second document is test data. Good = as uploaded, bad = the same pages with 10% or 25% misread letters."""
    from secondbrain.config import settings
    from secondbrain.rag.loaders.document_loader import SUPPORTED, load_document
    from secondbrain.rag.processors import cross_encoder
    from secondbrain.rag.processors.chunker import chunk_documents
    from secondbrain.rag.processors.quality_filter import screen_chunks, text_ratio

    if reason := cross_encoder.problem():
        sys.exit(f"The cross-encoder is needed: {reason}")
    current, min_text = settings.quality_min_score, settings.quality_min_text
    os.environ.update(QUALITY_MIN_SCORE="0", QUALITY_MIN_TEXT="0")  # only the scores are needed here
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in SUPPORTED)
    if len(files) < 2:
        sys.exit("At least two documents are needed: one for development, one for the test.")
    def score_file(path):
        out = []
        for share in (0.0, 0.10, 0.25):
            pages = load_document(path, path.name)
            for page in pages:
                page.page_content = garble(page.page_content, share)
            parts = chunk_documents(pages)
            if share:  # below the text minimum a chunk is never kept, so the slow cross-encoder is not needed
                readable = [c for c in parts if text_ratio(c.page_content) >= min_text]
                out += [(0.0, False, False)] * (len(parts) - len(readable))
                parts = readable
            parts, _, _ = screen_chunks(parts, {p.metadata["page_index"]: p.page_content for p in pages})
            out += [(c.metadata["quality_score"], text_ratio(c.page_content) >= min_text, share == 0) for c in parts]
        return out

    data = {"dev": [], "test": []}
    with ThreadPoolExecutor(2) as pool:  # the cross-encoder itself already uses several cores
        for i, (path, items) in enumerate(zip(files, pool.map(score_file, files))):
            data["test" if i % 2 else "dev"] += items
            print(f"{path.name}: {'test' if i % 2 else 'development'}, {sum(good for *_, good in items)} passages")

    def scores(items, theta):
        kept = [(ok and q >= theta, good) for q, ok, good in items]
        good_kept = sum(k for k, g in kept if g) / sum(g for _, g in kept)
        garbled_kept = sum(k for k, g in kept if not g) / sum(not g for _, g in kept)
        # balanced: good and garbled text count the same, however many garbled copies the simulation makes
        return {"balanced accuracy": (good_kept + 1 - garbled_kept) / 2, "good kept": good_kept, "garbled kept": garbled_kept}

    best = choose(grid(0.30, 0.90), current, lambda t: round(scores(data["dev"], t)["balanced accuracy"], 2))
    show("theta_1", current, best, lambda t: {
        f"{part}: {k}": v for part in ("dev", "test") for k, v in scores(data[part], t).items()})
    return best


if __name__ == "__main__":
    commands = {"answer": answer, "router": router, "tools": tools, "memory": memory, "chunks": chunks}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    commands[sys.argv[1]](*sys.argv[2:])
