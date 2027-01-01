<div align="center">

# 🧠 Agentic Knowledge Navigator

### Intelligent Document Management with Hybrid Memory (codebase: SecondBrain)

*An intelligent knowledge management system powered by Agentic RAG, LangGraph, Long-Term Memory, and the Model Context Protocol (MCP).*

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.138-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agentic%20Workflow-7B42BC?style=for-the-badge)](https://www.langchain.com/langgraph)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![MongoDB](https://img.shields.io/badge/MongoDB-Memory-47A248?style=for-the-badge&logo=mongodb&logoColor=white)](https://www.mongodb.com/)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20Database-DC244C?style=for-the-badge)](https://qdrant.tech/)
[![Redis](https://img.shields.io/badge/Redis-Background%20Queue-D82C20?style=for-the-badge&logo=redis&logoColor=white)](https://redis.io/)

</div>

---

## 🚀 Overview

SecondBrain AI is a **production-ready AI knowledge assistant** designed to transform personal documents into a searchable, conversational knowledge base.

Unlike a traditional chatbot, SecondBrain combines **Retrieval-Augmented Generation (RAG)**, **LangGraph-based agent orchestration**, **short-term and long-term memory**, and the **Model Context Protocol (MCP)** to create an extensible AI assistant capable of understanding documents, remembering context across conversations, and exposing its capabilities to external AI clients.

The project follows a modular architecture with asynchronous document ingestion, background processing, vector search using **Qdrant**, persistent conversational memory through **MongoDB**, and containerized deployment using **Docker Compose**.

---

## ✨ Key Highlights

- 🧠 Agentic RAG powered by **LangGraph**
- 📄 Upload PDF, DOCX and TXT files and get answers that cite the document and page
- 🙋 Weak answers are not guessed: the question is passed to a person for review
- 🔍 Semantic vector search using **Qdrant**
- 🧠 Persistent long-term memory with **Mem0**
- 💬 Conversation state managed using **MongoDB Checkpointer**
- ⚡ FastAPI REST API
- 🔄 Redis + RQ background workers
- 🔌 Model Context Protocol (MCP) Server
- 🐳 Fully Dockerized architecture
- 📜 Structured logging and centralized error handling
- 🧪 Offline test suite that covers the SRS test cases, plus live smoke tests

---
# 📖 Project Overview

SecondBrain AI is a **production-ready personal knowledge assistant** that enables users to build an intelligent, searchable knowledge base from their own documents. Instead of relying solely on a large language model's built-in knowledge, SecondBrain retrieves relevant information from user-provided content and generates grounded, context-aware responses.

The system is built around an **Agentic Retrieval-Augmented Generation (RAG)** architecture powered by **LangGraph**. User requests are orchestrated through a multi-step workflow that performs intent routing, semantic retrieval, memory lookup, and response generation before returning a final answer.

To support real-world usage, SecondBrain combines multiple components into a modular backend:

- **FastAPI** for serving REST APIs
- **Qdrant** for semantic vector search
- **MongoDB** for conversation checkpoints and persistence
- **Mem0** for long-term memory management
- **Redis + RQ** for asynchronous background processing
- **Docker Compose** for reproducible deployment
- **Model Context Protocol (MCP)** for integration with external AI clients

The project follows production-oriented software engineering practices including modular architecture, centralized logging, environment-based configuration, containerization, background workers, and automated smoke testing.

Rather than being a simple chatbot, SecondBrain demonstrates how modern AI systems combine retrieval, reasoning, memory, orchestration, and external tools to build scalable intelligent applications.

---
# ✨ Features

## 🧠 AI & Intelligence

- Agentic Retrieval-Augmented Generation (RAG) powered by LangGraph
- Semantic document retrieval using Qdrant Vector Database
- Long-term memory using Mem0
- Short-term conversational memory with MongoDB Checkpointer
- Context-aware response generation using Google Gemini
- Multi-step workflow orchestration for intelligent query handling

---

## 📄 Document Processing

- PDF, DOCX and TXT ingestion (up to 20 MB / 300 pages; type, size, corruption and empty-text checks)
- Tracked states: Uploaded → Extracting → Chunked → Quality-checked → Embedded → Indexed (or Rejected / Deprecated)
- A new version of a file replaces the old one in search
- Automatic text extraction and cleaning
- Semantic chunking at topic changes, with contextual overlap
- Embedding generation
- Vector indexing for semantic search

---

## ⚙️ Backend & Infrastructure

- FastAPI REST API
- Asynchronous document processing using Redis + RQ
- Modular service-oriented architecture
- Centralized logging
- Custom exception handling
- Environment-based configuration
- Production-ready Docker deployment

---

## 🔌 Integrations

- Model Context Protocol (MCP) Server
- REST API endpoints
- Command Line Interface (CLI)

---

## 🧪 Quality & Reliability

- Offline unit, workflow and API tests (`pytest`), live smoke tests
- Dockerized development environment
- Persistent MongoDB storage
- Persistent Qdrant storage
- Modular project structure
---

# 🏗️ System Architecture

The following diagram illustrates the high-level architecture of SecondBrain AI.

<p align="center">
  <img src="assets/architecture-overview.png" alt="SecondBrain Architecture" width="100%">
</p>

SecondBrain follows a modular architecture where each component has a well-defined responsibility.

| Component | Responsibility |
|-----------|----------------|
| FastAPI | Exposes REST APIs |
| LangGraph | Orchestrates the AI workflow |
| Gemini | Generates responses |
| Qdrant | Stores vector embeddings |
| MongoDB | Stores conversation state |
| Mem0 | Manages long-term memory |
| Redis + RQ | Executes background jobs |
| MCP Server | Exposes tools for external AI clients |
---

# 🔄 Detailed Workflow

The following diagram illustrates the complete execution flow inside SecondBrain AI.

<p align="center">
  <img src="assets/architecture-detailed.png" alt="SecondBrain Detailed Workflow" width="100%">
</p>

## Request Flow

```text
Question (Streamlit / web page / REST / MCP)
   │
   ├─ resolve a follow-up question from the session history
   ├─ P1 router: no search | simple | complex
   ├─ recall active long-term memories
   ├─ P2 LO-MCP: expose only the predicted tools
   ├─ retrieve (once, or in the agent loop), grade, generate with citations
   ├─ P4 confidence gate: deliver | rewrite and retry once | pass to a person
   └─ save session and query log
```

## Document Upload Flow

```text
PDF / DOCX / TXT upload
   │  validate type, size, pages, corruption
   ▼
Redis queue ──► RQ worker (or directly, if no worker is running)
   │
   ├─ extract text page by page
   ├─ semantic chunking with overlap
   ├─ P4 quality filter: index | flag for review | reject
   ├─ Gemini embeddings (768 dimensions)
   └─ Qdrant `documents`, then the uploaded file is deleted
```

This architecture separates document ingestion from user interaction, enabling scalable background processing while keeping the API responsive.
---

# ⚙️ Tech Stack

| Category | Technologies |
|----------|--------------|
| **Programming Language** | Python 3.12 |
| **Backend Framework** | FastAPI |
| **AI Framework** | LangChain, LangGraph |
| **LLM** | Google Gemini |
| **Embeddings** | Gemini Embedding Model |
| **Vector Database** | Qdrant |
| **Memory** | Mem0, MongoDB Checkpointer |
| **Database** | MongoDB |
| **Background Processing** | Redis, RQ Worker |
| **Document Processing** | pypdf, python-docx |
| **User Interface** | Streamlit, plus a plain web page |
| **API Documentation** | Swagger / OpenAPI |
| **Protocol** | Model Context Protocol (MCP) |
| **Containerization** | Docker, Docker Compose |
| **Configuration** | Python Dotenv |
| **Testing** | Pytest, live smoke tests |
| **Version Control** | Git, GitHub |
---

# 📂 Project Structure

```text
SecondBrain/
│
├── secondbrain/
│   ├── agent/              # Agent orchestration
│   ├── agents/             # Specialized AI agents
│   ├── api/                # FastAPI endpoints
│   ├── cli/                # Command-line interface
│   ├── core/               # Logging & exceptions
│   ├── graph/              # LangGraph workflow
│   ├── mcp_server/         # MCP server implementation
│   ├── memory/             # Short & long-term memory
│   ├── models/             # Request & response models
│   ├── queues/             # Redis queue & worker
│   ├── rag/                # RAG pipeline
│   ├── tools/              # AI tools
│   ├── documents/          # Document registry, review queue
│   ├── lomcp/              # P2: tool prediction and schema cache
│   ├── routing/            # P1: query-complexity router
│   ├── storage/            # MongoDB: sessions, query log
│   ├── verification/       # P4: confidence gate
│   ├── web/                # Plain web page served at /
│   ├── data/               # Runtime data
│   └── main.py             # FastAPI application
│
├── ui/app.py               # Streamlit interface
├── eval/                   # Baselines, ablations, metrics, SUS
├── tests/                  # Offline tests and smoke_test.py
├── assets/                 # README images
├── logs/                   # Application logs
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── pyproject.toml
├── .env.example
└── README.md
```

---

## 📦 Core Components

| Module | Description |
|---------|-------------|
| **RAG Pipeline** | Document ingestion, chunking, embeddings, retrieval |
| **LangGraph** | Agent workflow orchestration |
| **Memory** | Short-term & long-term conversational memory |
| **FastAPI** | REST API layer |
| **Redis Worker** | Background document processing |
| **Qdrant** | Vector similarity search |
| **MongoDB** | Conversation persistence |
| **MCP Server** | External AI tool integration |
---

# 🔬 Research Extensions

The four research components follow the SRS and the equations of the IEEE paper.
[`docs/TRACEABILITY.md`](docs/TRACEABILITY.md) maps the claims of every project document to the code and lists what is
still open.

### P1: query-complexity router (`routing/classifier.py`)
Every question gets a probability for each level: `no_search`, `simple` (one retrieval) or `complex` (agent loop).
Clear cases come from rules, the others from a few-shot prompt. The router takes the **cheapest level whose cumulative
probability reaches 1 − ε** (ε = 0.15), because sending a hard question down the cheap path is the costlier mistake.
If the classification fails, the question is treated as `complex`. `ROUTER_MODE=encoder` is the second variant of the
paper: a classifier trained on question embeddings (`python -m eval.router train`), which needs no model call.

### P2: LO-MCP (`lomcp/`)
The tool manifest (schema and description vector of every tool) is cached in Redis and rebuilt only when a tool
changes. Only tools with similarity ≥ θ_t (0.35) and within δ (0.05) of the best match are exposed (k ≤ 3), and
document search always is. The agent has document tools and memory tools (`remember`, `forget`, `list_memories`). If the agent misses a tool it calls `request_tools`, and the full manifest is loaded once.
External MCP clients get the same selection through `discover_tools`.

### P3: AAM, asynchronous anti-drift memory (`memory/reflection.py`)
When a chat ends, a queued job extracts lasting facts and finds stored memories with similarity ≥ τ (0.80). An LLM
judge labels each pair `SAME`, `CONTRADICTS` or `UNRELATED`. A contradicted memory is marked deprecated in Qdrant with
a pointer to its successor, and the change is kept in MongoDB as an audit trail. Deprecated memories are never recalled.
A repeated fact only gets a new timestamp.

### P4: two-stage verification
**At upload** (`rag/processors/quality_filter.py`): repeated headers and footers are removed; tables of contents, symbol
noise and duplicates are rejected. Every other chunk gets `Q(c) = 0.7·s_ce + 0.3·h`: `s_ce` is the agreement of the chunk
with its source page, rated by a small local cross-encoder (`cross_encoder.py`), and `h` a length check times the share of
ordinary text. Chunks below θ₁ (0.50), garbled text and very short sentences are flagged for review.

**In the agent loop**: each search step is rated by its best similarity. A weak step is marked for the agent, and two weak
steps in a row end the loop, so an early mistake is not built upon.

**At answer time** (`verification/confidence.py`): `C = 0.4·s_top + 0.3·r + 0.3·g` (top similarity, share of passages
graded relevant, share of the answer's claims the passages support). An answer is delivered if C ≥ θ₂ (0.60) and it is not ungrounded. Otherwise the
question is rewritten and retried once; after that the system abstains and passes it to a person (`/review/escalations`).
A draft that only says "I could not find it" makes no claims, so g = 0 without a model call and the retry starts at once.

## Workflow (`graph/adaptive.py`)

```mermaid
flowchart TD
  S([START]) --> X["contextualize (follow-ups)"]
  X --> C{"classify (P1)"}
  C -- greeting --> CH[chat]
  C --> M[recall_memory]
  M -- no_search --> CH
  M --> T["select_tools (P2)"]
  T -- simple --> R[retrieve]
  T -- complex --> A[agent]
  A -- tool calls --> TN[tools] --> MO[monitor] --> A
  MO -- two weak steps --> E
  A -- done --> E[collect_evidence]
  R --> GR[grade] --> G[generate]
  G --> V{"verify (P4)"}
  E --> V
  V -- "C ≥ θ₂" --> F[finalize]
  V -- "retry once" --> W[rewrite] --> R
  GR -- nothing relevant --> W
  V -- abstain --> AB["abstain, pass to a person"] --> F
  CH --> F
  F --> Z([END])
```

On the first try, grading and the groundedness check share one model call (`GRADE_MODE=combined`), so a simple
question needs two model calls. `GRADE_MODE=separate` grades before generating.

## Settings

All settings are in `secondbrain/config.py` and are read from the environment on every access. The main ones:

| Env var | Default | Meaning |
|---|---|---|
| `ROUTER_EPSILON` | `0.15` | ε |
| `LOMCP_TOP_K` / `LOMCP_MIN_SIM` / `LOMCP_MARGIN` | `3` / `0.35` / `0.05` | k / θ_t / δ |
| `AAM_SIM_THRESHOLD` | `0.80` | τ |
| `QUALITY_ALPHA` / `QUALITY_MIN_SCORE` | `0.70` / `0.50` | α / θ₁ |
| `ROUTER_MODE` | `hybrid` | `hybrid` \| `heuristic` \| `llm` \| `encoder` |
| `STEP_MIN_SIM` | `0.65` | an agent search below this counts as weak |
| `CONF_ACCEPT` / `CONF_HIGH` | `0.60` / `0.80` | θ₂ / label "High" |
| `CONF_W_RETRIEVAL` / `CONF_W_RELEVANCE` / `CONF_W_GROUNDED` | `0.40` / `0.30` / `0.30` | w₁ / w₂ / w₃ |
| `LLM_MODEL` / `LLM_FALLBACK_MODEL` | `gemini-2.5-flash` / `gemini-3.5-flash-lite` | the fallback is used after one failed retry |
| `UPLOAD_MODE` | `auto` | `auto` (queue if a worker runs) \| `queue` \| `inline` |
| `AAM_MODE` | `queue` | `queue` (background thread if no worker runs) \| `background` \| `inline` |
| `DOCUMENTS_COLLECTION` / `MEMORIES_COLLECTION` | `documents` / `memories` | Qdrant collections |
| `ENABLE_ROUTER`, `ENABLE_LOMCP`, `ENABLE_AAM`, `ENABLE_VERIFY`, `ENABLE_MEMORY`, `FORCE_ROUTE` | on, on, on, on, on, empty | switches for baselines and ablations |
| `GRAPH_MODE` | `adaptive` | `agent` runs the original two-node loop |

> **Upgrading:** documents and memories stored before this version are in the old collections (`Learning_RAG` with
> 3072-dimension vectors, `User_Memory`). They are untouched but not searched. Upload the documents again.

## `/chat` contract

The request adds two optional fields, so existing clients keep working:

```json
POST /chat
{
  "query": "How many days of annual leave do I get?",
  "thread_id": 1,
  "user_id": "mandar",
  "session_end": false
}
```

`user_id` defaults to `str(thread_id)`. `session_end: true` triggers AAM reflection after the turn.

Example response on the `simple` route:

```json
{
  "answer": "You get 22 days of paid leave per year [hr_policy.pdf, p. 3].",
  "confidence": "High",
  "confidence_score": 0.872,
  "route": "simple",
  "grounded": true,
  "abstained": false,
  "needs_review": false,
  "escalation_id": null,
  "sources": [{"document": "hr_policy.pdf", "doc_id": "doc_1a2b3c", "page": "3", "score": 0.82, "snippet": "..."}],
  "metrics": {"latency_ms": 1482, "tokens": 640, "llm_calls": 2, "tools_selected": ["search_documents"], "retries": 0},
  "reflection": null
}
```

| Field | Values |
|---|---|
| `confidence` | `High` \| `Medium` (delivered), `Low` (abstained), `N/A` (no passages used), `Unverified` (verification off) |
| `abstained` / `escalation_id` | the system declined to answer / id of the question in the review queue |
| `sources` | cited pages; open one with `GET /documents/{doc_id}/pages/{page}` |

A question may have up to 1000 characters. Invalid input gives 400, an unavailable model 503, both with a clear `detail`.

## Tests and evaluation

```bash
pip install -r requirements-dev.txt && pytest -q      # offline: no network, databases or API key
python tests/smoke_test.py                            # live: needs the databases and a real key
```

Evaluation compares Naive RAG (`A_naive`), standard agentic RAG (`B_agentic`), the full system, four ablations
(`full_no_router`, `full_no_lomcp`, `full_no_aam`, `full_no_verify`) and the second router (`full_encoder_router`):

```bash
python -m eval.all        # everything below in one go, on its own collections; start it again to resume
python -m eval.all out/manuals eval/data/manual_queries.jsonl path/to/documents   # naive RAG against the full system on your documents
python -m eval.load_test eval/data/manual_queries.jsonl 20    # 20 users at once against the running API
# single mechanisms switched off (optional, not completed for the report): 30 test questions, about 350 model calls
python -m eval.all out/ablation eval/data/ablation_queries.jsonl path/to/documents B_agentic full full_no_router full_no_lomcp full_no_verify
```

`manual_queries.jsonl` has 100 questions about two laboratory manuals of the department (Machine Learning, QAI). The
manuals themselves are not in the repository. 42 questions are for development (choosing thresholds), 58 for testing.
`full_no_aam` is not in the ablation run: these questions contain no changing facts, so the memory ablation is measured
by `eval.memory_drift recall` ("none").

The single steps:

```bash
export DOCUMENTS_COLLECTION=eval_documents MONGO_DB=secondbrain_eval LLM_FALLBACK_MODEL=none
python -m eval.seed eval/data/sample_corpus
python -m eval.run_eval eval/data/sample_queries.jsonl out/results.jsonl [config ...]   # start again to resume
python -m eval.metrics out/results.jsonl              # faithfulness, context precision, answer relevancy
python -m eval.report out/results.scored.jsonl        # quality, stage latencies against the budget, paired tests
python -m eval.sweep out/results.jsonl                # coverage against selective error for different theta_2

python -m eval.router compare hybrid encoder          # P1: accuracy, under- and over-routing for different epsilon
python -m eval.lomcp_scaling                          # P2: 40 tools, measured and predicted token saving
python -m eval.memory_drift recall                    # P3: obsolete retrieval rate of AAM, age decay, no handling
python -m eval.memory_drift detect                    # P3: precision, recall and F1 of conflict detection
python -m eval.calibrate eval/data/sample_queries.jsonl   # score ranges of answerable and unanswerable questions
python -m eval.thresholds answer out/manuals/results.jsonl    # theta_2, chosen on development, checked on test questions
python -m eval.thresholds router                          # epsilon   (also: tools, memory, chunks <folder>)
python -m eval.pilot pilot.csv                        # SUS, answer relevance and time saved
```

The metrics follow the RAGAS definitions but are implemented in `eval/metrics.py`, because the `ragas` package needs a
newer LangChain than this project pins. `eval.all` scores the answers with `gemini-3.5-flash-lite` and
`gemini-embedding-001`. Google may serve `gemini-2.5-flash` with that same model (see `docs/TRACEABILITY.md`), so
compare with a judge of another model before quoting scores. The free tier accepts 15 model calls a minute and
500 a day per model. The evaluation waits between questions (`eval/pace.py`, `EVAL_RPM`), so this waiting is not part of the
measured response times. 100 questions need about 370 calls for the answers and 200 for the scores. The
committed data is small and synthetic; results for the report need your own
documents and about 100 questions.

---

# 🚀 Installation & Quick Start

## Prerequisites

Before getting started, ensure you have the following installed:

- Python 3.12 (pinned in `runtime.txt` and the `Dockerfile`)
- Docker & Docker Compose
- Git
- Google Gemini API Key

---

## Clone the Repository

```bash
git clone https://github.com/MandarGavali/SecondBrain.git
cd SecondBrain
```

---

## Configure Environment Variables

Create a `.env` file in the project root.

```env
GOOGLE_API_KEY=your_google_api_key

MONGODB_URI=mongodb://localhost:27017
QDRANT_URL=http://localhost:6333
REDIS_URL=redis://localhost:6379
```

---

## Run with Docker (Recommended)

Start the complete application stack:

```bash
docker compose up --build
```

This launches:

- FastAPI Server
- Streamlit interface (http://localhost:8501)
- Redis
- MongoDB
- Qdrant
- Background Worker

Swagger UI:

```
http://localhost:8000/docs
```

---

## Run Locally (Without Docker)

Create a virtual environment:

```bash
python -m venv venv
```

Activate it.

Windows:

```bash
venv\Scripts\activate
```

Linux / macOS:

```bash
source venv/bin/activate
```

Install dependencies and the cross-encoder for the upload check (24 MB, once):

```bash
pip install -r requirements.txt
python -m secondbrain.rag.processors.cross_encoder
```

Start the FastAPI server:

```bash
uvicorn secondbrain.main:app --reload
```

Start the worker in another terminal (optional: without it, uploads are indexed during the request):

```bash
python -m secondbrain.queues.worker
```

Start the Streamlit interface in a third terminal, then open http://localhost:8501:

```bash
pip install -r requirements-ui.txt
streamlit run ui/app.py
```

The API will be available at:

```
http://localhost:8000
```

Swagger UI:

```
http://localhost:8000/docs
```
---

# 🐳 Docker Deployment

SecondBrain is fully containerized using Docker Compose, making the entire application stack reproducible with a single command.

## Containers

| Container | Purpose |
|-----------|---------|
| `secondbrain-api` | FastAPI application |
| `secondbrain-ui` | Streamlit interface |
| `worker` | Ingestion and memory review; scale with `--scale worker=3` |
| `secondbrain-mongodb` | Conversation state & memory |
| `secondbrain-qdrant` | Vector database |
| `secondbrain-redis` | Background job queue |

---

## Start the Stack

```bash
docker compose up --build
```

Run in detached mode:

```bash
docker compose up -d
```

Stop the stack:

```bash
docker compose down
```

Rebuild after dependency changes:

```bash
docker compose up --build --force-recreate
```

---

## Verify Services

```bash
docker ps
```

Expected running containers:

- secondbrain-api
- secondbrain-ui
- the worker (named by Docker Compose)
- secondbrain-mongodb
- secondbrain-qdrant
- secondbrain-redis

---

## Persistent Storage

Docker volumes are used to persist application data.

| Volume | Stores |
|---------|--------|
| `mongodb_data` | MongoDB data |
| `qdrant_data` | Vector embeddings |
| `redis_data` | Queued jobs and the tool-schema cache |

This ensures conversations and indexed documents remain available even after restarting the containers.
---

# 📡 API Reference

Once the application is running, Swagger documentation is available at:

```
http://localhost:8000/docs
```

<p align="center">
  <img src="assets/swagger-ui.png" alt="Swagger UI" width="100%">
</p>

## REST Endpoints

| Method | Endpoint | Description |
|---------|----------|-------------|
| **POST** | `/upload` | Upload a PDF, DOCX or TXT file (202 when queued) |
| **GET** | `/documents` | All documents with state, pages and quality statistics |
| **GET** | `/documents/{doc_id}` | One document, e.g. to follow its state |
| **DELETE** | `/documents/{doc_id}` | Take a document out of search (marked Deprecated) |
| **GET** | `/documents/{doc_id}/pages/{page}` | Citation viewer |
| **POST** | `/chat` | Ask a question |
| **GET** | `/sessions?user_id=` | Chats of a user |
| **GET** | `/sessions/{id}` | Full conversation with sources |
| **POST** | `/sessions/{id}/end` | End a chat and start the memory review |
| **GET** | `/review/escalations` | Questions waiting for a person; `POST …/{id}/resolve` answers one |
| **GET** | `/review/chunks` | Flagged passages; `POST …/{flag_id}/approve` or `/reject` decides |
| **GET** | `/logs/summary` | Route mix, latency (median, 95th percentile), tokens |
| **GET** | `/jobs/{job_id}` | Status of a queued job |
| **GET** | `/healthz` | Liveness check |
| **GET** | `/system` | Every feature flag and threshold, grouped by extension |
| **POST** | `/route` | Router playground: how a query would be classified |
| **POST** | `/tools/predict` | LO-MCP playground: per-tool similarity and the bound subset |
| **GET / POST** | `/memories` | List or add long-term memories (`user_id`) |
| **DELETE** | `/memories/{memory_id}` | Forget a memory |
| **GET** | `/memories/history` | AAM audit trail of deprecated memories |

The Streamlit interface and the web page at `/` are built on these endpoints.

---

## Example Upload Request

```bash
curl -X POST \
  "http://localhost:8000/upload" \
  -F "file=@document.pdf"
```

---

## Example Chat Request

```json
POST /chat

{
  "query": "Summarize the uploaded document."
}
```
---

# 🔌 Model Context Protocol (MCP) Integration

SecondBrain includes a dedicated **Model Context Protocol (MCP) Server**, allowing external AI clients (such as Claude Desktop, Cursor, VS Code, and other MCP-compatible applications) to interact directly with the knowledge base.

Instead of exposing only REST APIs, MCP enables AI assistants to invoke tools, retrieve documents, and access memory through a standardized protocol.

## Available MCP Tools

| Tool | Description |
|------|-------------|
| `ask_secondbrain` | Query the complete RAG pipeline with memory support |
| `search_documents` | Semantic search; returns passages with document and page |
| `upload_document` | Index a local file inside `MCP_UPLOAD_DIR` (default: the home folder) |
| `remember`, `forget`, `list_memories` | Manage long-term memory |
| `end_session` | Mark a conversation as finished so long-term memory is reconciled in the background (AAM) |
| `discover_tools` | Describe a task; returns only the schemas of the tools relevant to it (LO-MCP tool search) |

---

## MCP Capabilities

- AI-assisted document search
- Agentic RAG workflow execution
- Long-term memory retrieval
- Knowledge base interaction
- Tool-based AI integration
- Standardized MCP interface

---

## MCP Architecture

```text
AI Client
(Claude Desktop / Cursor / VS Code)
            │
            ▼
      MCP Server
            │
            ▼
    SecondBrain Tools
            │
            ▼
 LangGraph Workflow
            │
     ┌──────┴────────┐
     ▼               ▼
 MongoDB         Qdrant
     │               │
     └──────┬────────┘
            ▼
      Google Gemini
```

The MCP server allows external AI systems to securely access the capabilities of SecondBrain without directly interacting with the internal application components.
---

# 🖼️ Screenshots

## System Architecture

<p align="center">
  <img src="assets/architecture-overview.png" width="100%">
</p>

---

## Engineering Workflow

<p align="center">
  <img src="assets/architecture-detailed.png" width="100%">
</p>

---

## FastAPI Swagger UI

<p align="center">
  <img src="assets/swagger-ui.png" width="100%">
</p>

---

# 🚧 Future Improvements

SecondBrain is designed with extensibility in mind. Some planned enhancements include:

- 🔐 User authentication and role-based access control
- 📚 Scanned documents (OCR), tables and images
- ☁️ Cloud storage integration (AWS S3, Google Cloud Storage)
- 🔍 Hybrid Search (Semantic + Keyword Search)
- ⚡ Streaming responses using Server-Sent Events (SSE)
- 📈 Observability with Prometheus & Grafana
- 📊 Monitoring and analytics dashboard
- 🧩 Plugin architecture for custom tools
- 🤖 Multi-agent collaboration workflows
- 🗣 Voice input and speech synthesis
- 🌍 Multi-language document support
- 🚀 Kubernetes deployment for horizontal scaling

---

# 🤝 Contributing

Contributions are welcome!

If you'd like to improve SecondBrain, please follow these steps:

1. Fork the repository
2. Create a feature branch

```bash
git checkout -b feature/your-feature
```

3. Commit your changes

```bash
git commit -m "Add new feature"
```

4. Push to your branch

```bash
git push origin feature/your-feature
```

5. Open a Pull Request

Please ensure your code follows the existing project structure and coding style.

---

# 📄 License

This project is licensed under the **MIT License**.

See the `LICENSE` file for more information.

---

# 🙏 Acknowledgements

This project was built using several outstanding open-source technologies.

Special thanks to the teams behind:

- LangChain
- LangGraph
- Google Gemini
- FastAPI
- Qdrant
- MongoDB
- Redis
- Mem0
- Docker
- Model Context Protocol (MCP)

Their work makes projects like SecondBrain possible.

---

<div align="center">

## ⭐ If you found this project interesting, consider giving it a star!

**Built with ❤️ by [Mandar Gavali](https://github.com/MandarGavali)**

</div>