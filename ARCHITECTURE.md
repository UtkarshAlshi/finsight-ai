# FinSight AI — Architecture

## System Context

```mermaid
C4Context
    title FinSight AI — System Context

    Person(user, "Analyst / Developer", "Asks financial questions via HTTP")

    System(finsight, "FinSight AI", "Multi-agent financial document Q&A system")

    System_Ext(openai, "OpenAI API", "Primary LLM — gpt-4o-mini (cheap) + gpt-4o (premium)")
    System_Ext(anthropic, "Anthropic API", "Optional LLM fallback")
    System_Ext(sec, "SEC EDGAR", "Public filings: 10-K, 10-Q, 8-K")
    System_Ext(langfuse, "Langfuse Cloud", "LLM trace observability (cloud-hosted)")

    Rel(user, finsight, "POST /query, SSE stream", "HTTPS")
    Rel(finsight, openai, "LLM calls (primary)", "HTTPS")
    Rel(finsight, anthropic, "LLM calls (fallback)", "HTTPS")
    Rel(finsight, sec, "Filing downloads via seed script", "HTTPS")
    Rel(finsight, langfuse, "Trace events", "HTTPS")
```

---

## Component Responsibilities

| Component | Responsibility |
|---|---|
| `api/` | FastAPI entrypoint, routing, middleware (request-id, logging, rate-limit) |
| `agents/graph.py` | LangGraph orchestrator: router → research → intent-selected agents (parallel) → synthesise → critic |
| `agents/research.py` | Hybrid retrieval + LLM draft synthesis with inline citations |
| `agents/analyst.py` | SQL queries over structured financials (stub in Phase 1) |
| `agents/sentiment.py` | Calls FinBERT ML service on the retrieved excerpts |
| `agents/ml_client.py` | HTTP client for the ML service (`ML_SERVICE_URL`), retries + circuit breaker |
| `agents/tickers.py` | Ticker extraction from symbols and company names |
| `agents/forecasting.py` | Calls Prophet ML service (stub in Phase 1) |
| `agents/critic.py` | PASS/FAIL groundedness check; loops back to synthesise ≤ 3 times |
| `llm/client.py` | `LLMClient` protocol + OpenAI / Anthropic implementations |
| `llm/router.py` | Routes tasks to cheap/premium model based on `TaskComplexity` enum |
| `llm/cache.py` | Redis semantic cache: embed → cosine search → return hit or miss |
| `llm/guardrails.py` | Prompt-injection detection, PII redaction, financial disclaimer injection |
| `rag/chunker.py` | Hierarchical chunking respecting 10-K section boundaries |
| `rag/ingest.py` | chunk → embed → upsert into Qdrant with rich metadata |
| `rag/retriever.py` | BM25 (Postgres tsvector) + dense (Qdrant) → RRF → rerank → top-k |
| `rag/stores.py` | Qdrant client wrapper + Postgres async wrapper |
| `ingestion/sec_edgar.py` | Async SEC EDGAR fetcher; idempotent by accession number |
| `ml/sentiment_service.py` | FinBERT FastAPI sub-app, served at `/sentiment/predict` by `ml/server.py` |
| `ml/forecast_service.py` | Prophet FastAPI sub-app: `/predict` endpoint |
| `ml/anomaly_service.py` | Isolation forest sub-app: `/predict` endpoint |
| `obs/tracing.py` | OTel tracer init + Langfuse Cloud integration |
| `obs/metrics.py` | Prometheus registry, counters, histograms |
| `eval/` | RAGAS runner + LLM-as-judge harness (built; not yet run live) |

---

## Data Flow — Sample Query

```
User: "What were Apple's main revenue drivers in fiscal 2023?"

1. POST /query → middleware (request-id, metrics) → rate-limit dependency (Redis token bucket)
2. LLM guardrails (injection / PII scan)
3. Redis semantic cache lookup, scoped to the question's tickers + years/quarters
   ├── HIT  → return cached response
   └── MISS → continue to graph
4. router node: classify intent (factual / analysis / sentiment / forecast) + extract tickers
5. research node:
      i.  BM25 search on Postgres tsvector (OR semantics, ts_rank_cd)
      ii. Dense search on Qdrant (query embedded via bge-large-en-v1.5)
          — filtered to the ticker when exactly one company is named
      iii.RRF fusion (k=60)
      iv. Cross-encoder rerank (bge-reranker-large) → top-5 chunks
      v.  LLM draft with [ticker:section] citations (skipped if nothing was retrieved)
6. enrich node — agents chosen by intent, run in parallel (asyncio.gather):
   a. analyst_node (analysis): MD&A excerpts → premium-LLM ratio analysis
   b. sentiment_node (sentiment): FinBERT on the retrieved excerpts via ML service
   c. forecasting_node (forecast): Prophet revenue forecast via ML service
   Each writes its own ml_outputs key (merge reducer); ML failures degrade to None.
7. synthesise node: premium LLM merges draft + context + ML outputs
   (pass-through when there is nothing to add and no critic feedback)
8. critic node: cheap LLM checks groundedness against context + ML outputs
   └── FAIL (and iterations < 3) → loop back to synthesise *with the critic's reason*
   └── PASS → final_answer;  3 FAILs → END with grounded=false
9. Write to Redis semantic cache (only grounded answers with sources)
10. Return answer + citations + grounded/route/cached (SSE with progress events, or JSON)
```

**Idempotent ingestion:** Each filing is processed at most once. The accession
number is written to a `processed_filings` marker only after the full chunk
upsert into both Postgres and Qdrant succeeds. A restart mid-ingest replays
from the last unfinished filing.

---

## Agent Graph — Sequence Diagram

```mermaid
sequenceDiagram
    participant C as Client
    participant API as FastAPI
    participant G as LangGraph
    participant RET as HybridRetriever
    participant PG as Postgres
    participant QD as Qdrant
    participant LLM as OpenAI
    participant CR as Critic

    C->>API: POST /query {question}
    API->>G: ainvoke(state)
    G->>G: router — classify intent
    G->>RET: research_node: retrieve(question)
    RET->>PG: BM25 tsvector search
    RET->>QD: dense vector search
    RET->>RET: RRF fusion + cross-encoder rerank
    RET-->>G: top-5 chunks + citations
    G->>LLM: research draft synthesis
    LLM-->>G: draft_answer
    G->>G: enrich — analyst / FinBERT / Prophet (by intent)
    G->>LLM: synthesise node — merge all outputs
    LLM-->>G: final draft
    loop critic loop (≤ 3)
        G->>CR: groundedness check
        alt FAIL
            CR-->>G: critique
            G->>LLM: revise draft
            LLM-->>G: revised draft
        else PASS
            CR-->>G: pass
        end
    end
    G-->>API: final_answer + citations
    API-->>C: JSON or SSE stream
```

---

## Key Tradeoffs

| Decision | Chosen | Alternative | Why |
|---|---|---|---|
| Agent framework | LangGraph | Plain asyncio | Explicit graph topology, built-in state, conditional loops |
| Retrieval | Hybrid BM25 + dense | Pure dense | BM25 captures exact ticker/section matches that dense vectors miss |
| LLM provider | OpenAI (primary) | Anthropic (primary) | gpt-4o-mini offers the best cost/quality ratio for cheap-tier tasks |
| LLM abstraction | Protocol + impls | LangChain LLMs | Zero extra abstraction; trivial to swap providers |
| Streaming | SSE | WebSocket | Simpler client; no bidirectional comms needed |
| Local Kafka | Redpanda | Full Kafka | Same API, much lighter for dev; production can swap to Confluent |
| Embeddings | bge-large-en-v1.5 | OpenAI ada-002 | Self-hosted (no per-query cost), competitive MTEB scores |
| Langfuse | Cloud-hosted | Self-hosted in compose | Removes one stateful service from local stack; see ADR-005 |
| Worker count | 1 uvicorn worker | Multiple workers | 1.3 GB model loaded per worker; single worker keeps memory bounded |

---

## Known Constraints

These are real limitations of the Phase 1 implementation, documented so
readers understand the scope of what was shipped.

| Constraint | Detail |
|---|---|
| CPU embedding inside Docker | Docker on macOS has no Metal/MPS access; all embedding inference runs on CPU. Query latency is ~60 s cold. See ADR-003. |
| Single uvicorn worker | `--workers 1` is intentional: the 1.3 GB bge-large model is loaded once at startup. Multiple workers would multiply memory consumption. |
| Model loading window at startup | The API is not ready to serve requests for ~15–30 s after container start while models load. The healthcheck `start_period: 30s` accounts for this. |
| 2 of 10 tickers indexed | AAPL and MSFT only (~3,400 chunks). CPU embedding throughput made full ingestion impractical in Phase 1. See ADR-004. |
| Eval harness not run live | RAGAS + LLM-judge harness is built and tested in unit tests; a live evaluation run with published scores is deferred to Phase 2. |
| Forecast history | The Prophet service uses a built-in annual revenue table for AAPL, MSFT and GOOGL only; other tickers get no forecast until revenue is parsed from filings (Phase 2). |
