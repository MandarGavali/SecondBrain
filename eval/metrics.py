"""RAGAS-style answer metrics, following the definitions in Es et al. (EACL 2024):

faithfulness       share of the answer's claims that the retrieved passages support
context precision  mean precision@k over the ranks that hold a relevant passage
answer relevancy   mean cosine similarity between the question and questions generated back from the answer

They are implemented here because the `ragas` package needs a newer LangChain than this project pins.
Each scored row costs 1 generation call and 1 embedding call, whatever the number of passages.

Usage: python -m eval.metrics out/results.jsonl     -> writes out/results.scored.jsonl
"""
import json
import statistics
import sys
from pathlib import Path

_PROMPT = """Judge one answer of a document assistant. Return ONLY JSON:
{{"claims": [{{"claim": "...", "supported": true}}], "relevant_passages": [ids], "questions": ["...", "...", "..."]}}

claims: every factual claim in the answer; supported = the passages state it directly.
relevant_passages: ids of the passages needed to answer the question.
questions: three different questions that this answer would fully answer.

Question: {question}

Answer: {answer}

Passages:
{passages}"""


def faithfulness(claims: list[dict]) -> float | None:
    return sum(bool(c.get("supported")) for c in claims) / len(claims) if claims else None


def context_precision(relevant: set[int], n: int) -> float | None:
    """relevant: 1-based ranks of the relevant passages among n retrieved ones."""
    if not n:
        return None
    ranks = sorted(r for r in relevant if 1 <= r <= n)
    return sum(i / r for i, r in enumerate(ranks, start=1)) / len(ranks) if ranks else 0.0


def _judge(prompt: str) -> str:
    """Scoring is not timed, so it waits out per-minute limits instead of failing fast like the request path."""
    from secondbrain.rag.llm import gemini_llm
    from secondbrain.utils.text import message_text

    return message_text(gemini_llm.execute_with_retry(lambda: gemini_llm.get_llm().invoke(prompt)).content)


def score_row(row: dict, llm=None, embed=None) -> dict:
    """Adds the three metrics. Abstained and passage-free answers are left unscored (None)."""
    out = {**row, "faithfulness": None, "context_precision": None, "answer_relevancy": None}
    passages = row.get("contexts") or []
    if row.get("abstained") or row.get("error") or not passages or not row.get("answer"):
        return out
    from secondbrain.lomcp.predictor import cosine
    from secondbrain.utils.jsonx import parse_json

    if llm is None:
        llm = _judge
    if embed is None:
        from secondbrain.rag.embeddings.gemini_embeddings import get_embedding_model
        embed = get_embedding_model().embed_documents
    data = parse_json(llm(_PROMPT.format(question=row["query"], answer=row["answer"],
                                         passages="\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1))))) or {}
    out["faithfulness"] = faithfulness(data.get("claims") or [])
    ids = {int(i) for i in data.get("relevant_passages") or [] if str(i).isdigit()}
    out["context_precision"] = context_precision(ids, len(passages))
    questions = [q for q in data.get("questions") or [] if isinstance(q, str)]
    if questions:
        base, *others = embed([row["query"], *questions])
        out["answer_relevancy"] = statistics.mean(cosine(base, v) for v in others)
    return out


def main(path: str) -> None:
    from dotenv import load_dotenv
    load_dotenv()
    from eval.pace import pace
    dst = Path(path).with_suffix(".scored.jsonl")
    done = {(r["config"], r["id"]) for r in map(json.loads, open(dst, encoding="utf-8"))} if dst.exists() else set()
    with open(dst, "a", encoding="utf-8") as out:  # appends, so a run stopped by the quota can continue
        for line in open(path, encoding="utf-8"):
            row = json.loads(line)
            if (row["config"], row["id"]) in done:
                continue
            pace()
            out.write(json.dumps(score_row(row), ensure_ascii=False) + "\n")
            out.flush()
            print(f"[{row['config']}] {row['id']} scored")


if __name__ == "__main__":
    main(sys.argv[1])
