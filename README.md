# FinSight AI

FinSight AI is a portfolio project demonstrating production-engineering
patterns applied to financial document Q&A. It retrieves relevant SEC
filing sections via hybrid RAG (BM25 + dense + RRF + cross-encoder
reranking), routes queries through a multi-agent LangGraph pipeline,
and synthesises cited answers using an LLM. The goal is a working,
observable, evaluable system — not a polished product.

---

## Current Status

**Phase 1 complete** — 2026-05-31. See [ROADMAP.md](ROADMAP.md) for what's next.

### Working
- 7-service docker-compose stack (Postgres, Qdrant, Redis, Redpanda, API, ML, web UI)
- SEC EDGAR ingestion pipeline with idempotent upsert — via CLI, `POST /admin/ingest`, or Airflow
- Alembic migrations (`make migrate`)
- Hybrid retrieval: BM25 (Postgres tsvector, OR-semantics) + dense (Qdrant) → RRF → cross-encoder
  rerank; each leg degrades independently if its store is down
- Multi-agent LangGraph graph: router → research → intent-selected agents (analyst / FinBERT
  sentiment / Prophet forecast, in parallel) → synthesise → critic (feedback loop ≤ 3)
- SSE streaming with live pipeline progress, citations and a groundedness flag
- Redis token-bucket rate limiting and a semantic cache partitioned by company + period
  (both fail open when Redis is down); circuit breakers on LLM and ML calls
- Next.js chat UI (progress, sources, verified/cached badges)
- RAGAS + LLM-judge evaluation harness, provider-aware (works on Groq's free tier)
- Observability: structured logging, OTel tracing, Prometheus metrics, cloud Langfuse,
  `/ready` dependency checks

### Deferred
- Full 10-ticker ingestion (blocked on CPU embedding throughput inside Docker)
- Published RAGAS scores from a live evaluation run (`make eval` is ready; needs an ingested stack)
- Conversation memory across turns (`session_id` is accepted but not yet used)

See [CHANGELOG.md](CHANGELOG.md) for the bug-fix and hardening pass in 0.2.0.

---

## Demo

Query: *"What were Apple's total net sales in fiscal year 2025?"*

Apple's total net sales in fiscal year 2025 were $416,161M [AAPL:item_8_financial (2025-10-31)], representing 6% growth over fiscal 2024's $391,035M [AAPL:item_7_mda (2025-10-31)].

Source: Apple Inc. 2025 Form 10-K, accession `0000320193-25-000079`

(verifiable on SEC EDGAR). Full SSE stream with citations returned
in ~45s on CPU inside Docker. See Quickstart to run locally.

---

## Quickstart

```bash
# 1. Configure environment
cp .env.example .env
# Edit .env — set either GROQ_API_KEY (free, recommended) or OPENAI_API_KEY,
# plus SEC_EDGAR_USER_AGENT

# 2. Start infrastructure
make up

# 3. Run database migrations
make migrate

# 4. Seed AAPL + MSFT (10–20 min on CPU; uses MPS automatically if on Apple Silicon host)
make ingest

# 5. Query (or open the web UI at http://localhost:3000)
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What were Apple'\''s main revenue drivers in fiscal 2025?", "stream": false}'

# 6. Check every dependency is reachable
make ready
```

See [docs/runbooks/local-setup.md](docs/runbooks/local-setup.md) for a full walkthrough
including prerequisites, expected timings, and troubleshooting.

---

## Architecture

### Interactive Diagram (Best for Desktop)

```mermaid
flowchart TD
    Client["Client (HTTP / SSE)"]
    API["FastAPI API\n(port 8000)"]
    LG["LangGraph Orchestrator\nrouter → research → agents → synthesise → critic"]
    WEB["Next.js UI\n(port 3000)"]
    RET["Hybrid Retriever\nBM25 + dense → RRF → rerank"]
    PG["Postgres 16\n(pgvector, BM25)"]
    QD["Qdrant 1.12\n(dense vectors)"]
    ML["ML Service\n(FinBERT, Prophet)"]
    Redis["Redis 7\n(semantic cache, rate limits)"]
    OAPI["Groq / OpenAI API\n(primary LLM)"]
    ANT["Anthropic API\n(optional fallback)"]
    LF["Langfuse Cloud\n(trace observability)"]
    SEC["SEC EDGAR\n(public filings)"]
    RP["Redpanda\n(Kafka-compat event bus)"]

    Client --> WEB
    WEB -->|/api/v1/query SSE| API
    Client -->|POST /query| API
    API --> LG
    LG --> RET
    RET --> PG
    RET --> QD
    LG --> ML
    API --> Redis
    LG -->|synthesis| OAPI
    LG -.->|fallback| ANT
    API -->|traces| LF
    SEC -->|ingestion| PG
    SEC -->|ingestion| QD
    RP -.->|future: news stream| API
```

### Static Diagram (Mobile Friendly)

<img width="1622" height="877" alt="Screenshot 2026-06-06 at 4 51 20 PM" src="https://github.com/user-attachments/assets/98fdfb8e-d623-4314-ad75-f6fd1a281b47" />


See [ARCHITECTURE.md](ARCHITECTURE.md) for component breakdown and sequence diagrams.

---

## What This Project Demonstrates

- **Multi-agent orchestration** via LangGraph with explicit state, reducers, intent-based
  routing, a critic feedback loop, and parallel agent execution
- **Hybrid RAG** combining lexical (BM25/tsvector) and semantic (dense vectors) retrieval,
  fused with Reciprocal Rank Fusion and cross-encoder reranking
- **Tiered LLM routing** — cheap model for classification, premium model for synthesis
- **Semantic caching** in Redis to avoid redundant LLM calls on similar queries
- **Idempotent ingestion** pipeline with per-filing deduplication against SEC EDGAR
- **Production observability** stack: structured JSON logging, OTel traces → Langfuse,
  Prometheus counters/histograms
- **Evaluation harness** with RAGAS metrics and an LLM-as-judge groundedness check
- **Self-hosted inference** — embedding and reranking run locally, no per-query API cost

---

## Tech Stack

| Component | Technology | Role |
|---|---|---|
| API | FastAPI 0.115, uvicorn (1 worker) | HTTP entrypoint, SSE streaming |
| Agents | LangGraph 0.2 | Multi-agent orchestration |
| Primary LLM | Groq llama-3.3-70b (free) / OpenAI gpt-4o | Tiered routing: cheap classification + premium synthesis |
| Optional LLM | Anthropic claude-haiku / claude-sonnet | Fallback provider |
| Embeddings | BAAI/bge-large-en-v1.5 (1024-dim) | Self-hosted dense retrieval |
| Reranker | BAAI/bge-reranker-large | Cross-encoder reranking |
| Vector DB | Qdrant 1.12 | Dense vector search |
| Relational DB | Postgres 16 + pgvector | BM25 tsvector, structured data |
| Cache | Redis 7 | Semantic cache, rate limiting |
| Streaming | Redpanda (Kafka-compat) | Event bus (future news stream) |
| Observability | structlog, OTel, Prometheus, Langfuse Cloud | Logging, tracing, metrics |
| Eval | RAGAS 0.2, LLM-as-judge | Retrieval + generation quality |
| ML services | FinBERT, Prophet, scikit-learn isolation forest | Sentiment, forecast, anomaly |
| Packaging | Python 3.11, uv | Dependency management |

---

## Indexed Data

- **Tickers:** AAPL, MSFT (2 of 10 originally planned)
- **Volume:** ~3,400 chunks in Qdrant
- **Source:** 10-K and 10-Q filings from SEC EDGAR
- **Expand:** `uv run python scripts/seed_qdrant.py --tickers GOOGL,META,...`

CPU embedding throughput was the limiting factor for Phase 1 scope.
See [ADR-004](docs/adr/ADR-004-scope-reduction-two-tickers.md).

---

## Performance Notes

- **Cold query latency:** ~60 s on CPU inside Docker (embedding + BM25 + dense + rerank + LLM)
- **Bottleneck:** CPU inference for the 1.3 GB embedding model inside Docker;
  Docker on macOS has no Metal/MPS access, so all embedding runs on CPU
- **Host ingestion:** uses MPS automatically when available (Apple Silicon),
  which is significantly faster than CPU for batch embedding
- **Single worker:** uvicorn runs with `--workers 1` to avoid loading the
  1.3 GB model twice in memory

---

## Folder Structure

```
finsight-ai/
├── src/finsight/      # application source
│   ├── agents/        # LangGraph nodes, state, ticker extraction, ML client
│   ├── api/           # FastAPI app, routes, middleware
│   ├── db.py          # shared async engine + schema
│   ├── eval/          # RAGAS runner, LLM judge, dataset
│   ├── ingestion/     # SEC EDGAR fetcher + end-to-end ingest pipeline
│   ├── llm/           # LLM client, router, cache, guardrails
│   ├── ml/            # FinBERT, Prophet, anomaly services
│   ├── obs/           # logging, tracing, metrics
│   └── rag/           # chunker, ingest, retriever, stores
├── migrations/        # Alembic migrations
├── web/               # Next.js chat UI
├── airflow/           # daily ingestion DAG
├── scripts/           # seed_qdrant.py, run_eval.py
├── tests/             # unit + integration + eval
├── deploy/            # Dockerfiles (api, ml, web), k8s notes
├── docs/
│   ├── adr/           # Architecture Decision Records
│   └── runbooks/      # operational guides
├── docker-compose.yml
├── pyproject.toml
├── Makefile
└── ARCHITECTURE.md / ROADMAP.md / CHANGELOG.md
```

---

## Links

- [ARCHITECTURE.md](ARCHITECTURE.md) — component diagram, sequence diagram, known constraints
- [ROADMAP.md](ROADMAP.md) — 4-phase plan with Phase 1 retrospective
- [CHANGELOG.md](CHANGELOG.md) — version history
- [docs/adr/](docs/adr/) — Architecture Decision Records (ADR-001 through ADR-005)
- [docs/runbooks/local-setup.md](docs/runbooks/local-setup.md) — local bring-up guide
