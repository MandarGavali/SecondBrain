# Traceability: project documents and code

Checked line by line on 28 December 2026 against the files in `checking done/` (SRS, synopsis, workbook, progress report,
presentation, review paper, literature survey) and the IEEE paper in `Final aligned docs/`.

## IEEE paper

| Paper | Claim | Code | State |
|---|---|---|---|
| Eq. 1 | 768-dimension Gemini embeddings, cosine similarity | `gemini_embeddings.py` | Done |
| Eq. 2, Table VI | Latency per stage, against a budget | query log `stages_ms`, `eval/report.py` | Measured; 3 s not met on the free tier |
| Eq. 3 | Cheapest level with cumulative probability ≥ 1 − ε; ε = 0 is the full agent | `routing/classifier.py` | Done |
| Eq. 4 | Share and mean latency per level | `GET /logs/summary` | Done |
| P1 | Level 0 covers greetings, clarifications and the conversation itself | `routing/classifier.py` | Done |
| P1 | Few-shot prompt; decisions, posterior and cost are logged | `routing/classifier.py`, `storage/sessions.py` | Done |
| P1 | Trained encoder as second variant | `routing/encoder_router.py`, `eval/router.py` | Done; calibration run open |
| Eq. 5, 6 | θ_t = 0.35, δ = 0.05, k = 3, search always exposed, Redis manifest | `lomcp/predictor.py` | Done |
| P2 | One fallback to the full manifest | `graph/adaptive.py` (`request_tools`) | Done |
| Eq. 7, 8 | Token saving, 40-tool registry, measured and predicted | `eval/lomcp_scaling.py` | Done |
| Table II | Six MCP tools | `mcp_server/tools/` | Done, plus `end_session` and `discover_tools` |
| Sec. IV | The agent can call document search **and memory tools** | `tools/memory.py` | Done |
| Eq. 9–11 | Only active memories; τ = 0.80; SAME refreshes the timestamp; deprecate with pointer | `memory/` | Done |
| P3 | Age-decay baseline | `MEMORY_DECAY`, `eval/memory_drift.py` | Done |
| Eq. 12 | Q(c) = 0.7·s_ce + 0.3·h, cross-encoder against the source page | `cross_encoder.py`, `quality_filter.py` | Done, see note 1 |
| P4 | Headers, footers and fragments do not reach the index | `document_loader.py`, `chunker.py` | Done |
| Eq. 13, 14 | C with g = supported claims / claims; deliver, retry once, abstain | `verification/confidence.py` | Done |
| Alg. 1 | Rewrite(q, E) uses the passages that failed | `query_rewriter_service.py` | Done |
| Security | Allow-listed upload folder, retrieved text is data only | `agent/service.py`, prompts, `tools/memory.py` | Done |
| Eq. 15–18 | Faithfulness, context precision, answer relevancy, ORR, SUS | `eval/` | Done |
| Sec. VII | F1 of conflict detection, hallucination and abstention rate, θ₂ sweep, prompt and completion tokens | `eval/` | Done |
| Sec. VII | Wilcoxon test, bootstrap 95% intervals | `eval/stats.py` | Done |
| Sec. VII | Institutional corpus, pilot with 10–15 users | – | **Open** |

## Other documents

| Document | Claim | Code | State |
|---|---|---|---|
| SRS 4.1 | PDF, DOCX, TXT; 20 MB, 300 pages, 1,000 characters; validation | `document_loader.py`, `queues/jobs.py` | Done |
| SRS 6.3 | Data objects, including Message.msg_id and the query log | MongoDB, Qdrant, Redis | Done |
| SRS 6.4.3 | 50-page PDF within 2 minutes | 109 s before the cross-encoder was added, which takes about 13 s for 58 pages | Repeat the test |
| SRS 6.4.3 | 20 concurrent users | `tests/test_api.py`, with a simulated model | Server side only |
| SRS 6.4.4 | Document, memory and query states | `documents/registry.py`, query log `states` | Done |
| SRS 7.4.1 | Class diagram | see below | Done |
| Synopsis | Semantic chunking and semantic verification at ingestion | `chunker.py`, `cross_encoder.py` | Done |
| Synopsis | Detect uncertain **intermediate** reasoning before errors spread | `graph/adaptive.py` (`monitor`) | Done |
| Synopsis | Hybrid memory, MCP access, asynchronous processing | `memory/`, `mcp_server/`, `queues/` | Done |
| Workbook | Median response time under 3 s | about 1.5 to 2.2 s when Gemini answers normally | Not met on the free tier |
| Workbook | API keys only on the backend, documents handled securely | no key reaches either UI; uploads are deleted after indexing | Done |
| Presentation | The updated policy wins, the old rule is marked as superseded | answer and agent prompts, `REPLACE_SAME_NAME` | Done, checked live |
| Presentation | Weak answers go to a person | `documents/review.py`, Review page | Done |
| Review paper, survey | Router, LO-MCP, AAM, two-stage verification, citations | as above | Done |
| Progress report | Six layers, supported formats, citation on every answer | as above | Done |

### Class diagram

| Diagram | Code | Diagram | Code |
|---|---|---|---|
| ApiController | `api/` | ConfidenceGate | `verification/confidence.py` |
| DocumentService | `queues/jobs.py`, `rag/pipeline.py` | SessionStore | `storage/sessions.py` |
| Chunker | `rag/processors/chunker.py` | VectorStore | `rag/vectorstore/qdrant_store.py` |
| QualityFilter | `rag/processors/quality_filter.py` | MemoryManager | `memory/memory_manager.py`, `long_term.py` |
| EmbeddingClient | `rag/embeddings/gemini_embeddings.py` | ReflectionWorker | `memory/reflection.py` |
| AgentWorkflow | `graph/adaptive.py` | ToolPredictor, SchemaCache | `lomcp/predictor.py`, `cache.py` |
| QueryRouter | `routing/classifier.py` | | |

## SRS test cases (Table 18)

| ID | Automated test | Live run |
|---|---|---|
| TC-01 valid 10-page PDF | `test_tc01_…` | Passed (50 pages) |
| TC-02 empty or corrupt file | `test_tc02_…`, `test_invalid_files_…` | Passed |
| TC-03 greeting | `test_tc03_…` | Passed |
| TC-04 simple question | `test_tc04_tc06_…` | Passed |
| TC-05 comparison of two documents | `test_tc05_…` | Passed |
| TC-06 citation | `test_tc04_tc06_…` | Passed |
| TC-07 not in the documents | `test_tc07_t8_…` | Passed |
| TC-08 one tool among many | `test_tc08_…`, `test_t9_one_tool_among_forty` | Passed (12 of 12, 40 tools, first version) |
| TC-09 contradicting fact | `test_tc09_…` | Passed |
| TC-10 Gemini error | `test_tc10_…` | Retry, fallback model and clear message seen during rate limits |

Annexure C, T12 (90% of 100 queries under 3 s) has not been run.

## Measurements so far

Small synthetic data: they show that the methods work, not how well. Do not quote them as results.

**P1, 36 test questions, ε = 0.10.** Rules and prompt: 78% right, 0% under-routed, 22% over-routed (some because of rate
limits). Trained encoder before calibration: 58% right, 0% under-routed; at ε = 0.50 it was 100% right, so its ranking is good
and its probabilities are too cautious.

**P2, 40 tools, first version (δ = 0.08).** 172 instead of 1938 schema tokens (−91%), right tool in 12 of 12 probes.

**P3, 10 changed and 5 stable facts, k = 5.**

| System | ORR | Current fact first | Valid old fact first |
|---|---|---|---|
| AAM | 0.00 | 100% | 100% |
| Age decay (λ = 0.01 per day) | 0.00 | 100% | 0% |
| No drift handling | 0.54 | 10% | 100% |

Conflict detection on 20 labelled pairs: precision, recall and F1 = 1.00.

**P4, stage 1.** On six real PDF and Word files 377 of 381 chunks (tables of contents not counted) were kept; a simulated
bad scan was blocked completely.

**P4, stage 2, first version, 10 questions.** Naive RAG, agentic RAG and the full system answered all 6 answerable questions
correctly. The full system passed all 3 unanswerable ones to a person. To be repeated with the current version.

## Notes: what to change in the documents

1. **Eq. 12 needs two additions.** Garbled text is part of its own page, so the cross-encoder rates it near 1. The code
   therefore also requires a minimum share of ordinary text (0.60). A long page is cut off by the model, so each chunk
   is compared with the part of the page around it, using its first, middle and last sentence.
2. **P1** uses rules for clear cases before the few-shot prompt. The paper mentions only the prompt.
3. **Status sentences** are out of date: the paper ("being integrated", "no measurements"), the SRS ("planned for Semester
   II", Table 18 "To be tested") and the presentation (Stage-I status).
4. **Latency target:** the workbook says median, the SRS and the paper say 95th percentile. Choose one.
5. **Tool vectors:** SRS 8.1 says Qdrant, SRS 7.3.2 and the paper say Redis. The code uses Redis.
6. **Activity diagram:** it recalls memory before classifying and selects tools only for complex questions. SRS 3.4.3 and the
   code classify first and select tools for levels 1 and 2.
7. **RAGAS:** the metrics follow the RAGAS definitions but are implemented in the project.
8. **Page numbers** are exact for PDF. DOCX uses Word's saved page breaks; without them, and for TXT, parts of about
   3,000 characters count as pages.
9. An ungrounded answer (g < 0.5) is never delivered, even if C ≥ θ₂. This is stricter than Eq. 14.
