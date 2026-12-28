# SRS traceability

How the code meets the final SRS (`checking done/SRS_Project_Report_3.docx`). Checked on 28 December 2026.

## Requirements

| SRS | Requirement | Where | State |
|---|---|---|---|
| 4.1.1 | PDF, DOCX, TXT up to 20 MB / 300 pages | `rag/loaders/document_loader.py` | Done |
| 4.1.2 | Type, size, empty-text and safe-path checks; queries up to 1,000 characters | `document_loader.py`, `queues/jobs.py`, `agent/service.py` | Done |
| 1.9 | 768-dimension embeddings, overlapping chunks | `gemini_embeddings.py`, `chunker.py` | Done |
| 3.4.2 M1 | Quality score Q(c) ≥ θ₁, reject or flag | `quality_filter.py`, `documents/review.py` | Done |
| M2 | Cumulative-risk router, ε = 0.10 | `routing/classifier.py` | Done |
| M3 | LO-MCP: θ_t = 0.35, k ≤ 3, search always exposed, Redis manifest, one fallback to all tools | `lomcp/`, `graph/adaptive.py` | Done |
| M4 | Retrieve, grade, rewrite at most once, cite document and page | `graph/adaptive.py` | Done |
| M5 | C = 0.4·s_top + 0.3·r + 0.3·g, θ₂ = 0.60, one retry, then escalate | `verification/confidence.py`, `documents/review.py` | Done |
| M6 | AAM after the session, τ = 0.80, deprecate with successor, audit trail | `memory/reflection.py` | Done |
| M7 | REST API, MCP server, Streamlit chat, upload page, citation viewer | `api/`, `mcp_server/`, `ui/app.py` | Done |
| M8 | Query log, baselines, ablations, RAGAS metrics, SUS | `storage/sessions.py`, `eval/` | Tools done, study open |
| 6.3 | Document, Chunk, Session, Memory, ToolSchema, QueryLog | MongoDB, Qdrant, Redis | Done |
| 6.4.4 | Document states | `documents/registry.py` | Done |
| 6.4.3 | 50-page PDF within 2 minutes | measured: 109 s for 222 passages on the free tier | Met |
| 6.4.3 | Response under 3 s (95th percentile) | about 1.5 to 2.2 s when Gemini answers normally | **Not met on the free tier** |
| 6.4.3 | 20 concurrent users | `tests/test_api.py`, with a simulated model | Server side only |
| 6.4.3 | Jobs recover after a restart; retries; no sensitive data in logs | RQ retry, Redis append-only file, `call_llm` | Done |
| 4.4 | Pilot with 10–15 users, SUS ≥ 75, 40% less search time | `eval/sus.py` computes the score | **Open** |

## Test cases (SRS Table 18)

| ID | Automated test | Live run |
|---|---|---|
| TC-01 valid 10-page PDF | `test_tc01_…` | Passed (50 pages) |
| TC-02 empty or corrupt file | `test_tc02_…`, `test_invalid_files_…` | Passed |
| TC-03 greeting | `test_tc03_…` | Passed |
| TC-04 simple question | `test_tc04_tc06_…` | Passed |
| TC-05 comparison of two documents | `test_tc05_…` | Passed |
| TC-06 citation | `test_tc04_tc06_…` | Passed |
| TC-07 not in the documents | `test_tc07_t8_…` | Passed (3 of 3 declined) |
| TC-08 one tool among many | `test_tc08_…`, `test_t9_one_tool_among_forty` | Passed (12 of 12, 40 tools) |
| TC-09 contradicting fact | `test_tc09_…` | Passed |
| TC-10 Gemini error | `test_tc10_…` | Retry, fallback model and clear message seen during rate limits |

Annexure C, T12 (90% of 100 queries under 3 s) has not been run.

## First measurements

10 questions on the 4-document sample corpus. Too small for the report; repeat with about 100 questions on real documents.

| System | Correct (6) | Declined unanswerable (3) | Context precision | Tokens per question |
|---|---|---|---|---|
| Naive RAG | 6 | 0 (says "not found") | 0.70 | 712 |
| Standard agentic RAG | 6 | 0 (says "not found") | 0.78 | 1743 |
| Full system | 6 | 3 (passed to a person) | 1.00 | 1809 |

Context precision counts an answer without relevant passages as 0. The full system abstained on those questions and they are
not scored, so its 1.00 is not directly comparable. Latency is left out because the free tier delayed calls by up to 7 s.

LO-MCP with 40 tools: 172 instead of 1938 schema tokens per question (−91%), right tool exposed in 12 of 12 probes.
With the 4 real tools the saving is small, and `request_tools` uses part of it (SRS risk 4).

## Interpretations

- **Page numbers:** PDF pages are exact. DOCX pages come from the page breaks Word saved in the file. TXT has no pages, so
  form feeds or parts of about 3,000 characters are used.
- **Grading and groundedness** share one model call on the first try to save latency. `GRADE_MODE=separate` grades first.
- **Stricter than the formula:** an ungrounded answer (g < 0.5) is never delivered, even if C ≥ θ₂.
- **Extra LO-MCP rule:** a tool must also be within 0.08 of the best match. Gemini similarities are all above θ_t, so
  θ_t alone would not narrow the list.
- **Tool vectors** are in Redis (SRS 7.3.2), not in Qdrant (8.1 mentions both).
- **RAGAS** metrics are implemented from their definitions, because the package needs a newer LangChain.
- **New file, same name:** the older version is marked Deprecated (`REPLACE_SAME_NAME=0` turns this off).
