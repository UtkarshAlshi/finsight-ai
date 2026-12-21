# Changelog

All notable changes to this project will be documented in this file.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
This project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.2.0] — 2026-12-21 — Bug-fix and completion pass

### Fixed — agents and orchestration
- **Enrichment agents overwrote each other.** Analyst, sentiment and forecast each returned a
  full `ml_outputs` dict that was merged with `dict.update`, so only the last agent's output
  survived. `ml_outputs` now has a merge reducer and agents write only their own key.
- **Sentiment never ran.** It ran in parallel with research and scored `retrieved_context`,
  which was always empty at that point. Research now runs first; enrichment runs after it.
- **Router intent was ignored.** Every query paid for every agent. Intent now selects the
  agents (factual → none, analysis → analyst, forecast → Prophet, sentiment → FinBERT).
- **Critic retry loop was a no-op.** A FAIL re-ran synthesis with the identical prompt.
  The critic now returns a reason, which synthesis receives along with the source excerpts.
  Verdict parsing is strict (`"FAIL: … would not PASS"` used to count as a pass), and the
  critic sees forecast/sentiment data, so model-derived figures no longer fail automatically.
- Ticker detection only matched upper-case symbols; "Apple" or "Microsoft" never reached the
  analyst or forecast agents. Company names are recognised, and a bare "V" no longer matches.
- Research filters retrieval to a single named company, and skips the LLM call (rather than
  inviting a hallucination) when nothing was retrieved.

### Fixed — services and wiring
- **ML endpoints were unreachable.** Agents posted to `localhost:8001/predict` and `/forecast`;
  the server serves `/sentiment/predict` and `/forecast/forecast`, and in Docker the host is `ml`.
  The ML Dockerfile also started only the sentiment app. Now there is a `ML_SERVICE_URL`
  setting and correct paths, and the container runs the unified server.
- **Prophet never produced a forecast**: `cmdstanpy` 1.3 is incompatible with prophet 1.1.6's
  bundled CmdStan (`no attribute 'stan_backend'`). Pinned `cmdstanpy==1.2.5`. Also disabled
  yearly seasonality on annual data and step forecasts from the fiscal year-end.
- FinBERT warm-up never ran (mounted sub-app lifespans don't execute), so the first call
  exceeded the agent timeout. The unified server now warms it.
- **Groq was sent OpenAI model names** (`gpt-4o-mini`) and every call failed. Added
  `LLM_GROQ_CHEAP_MODEL` / `LLM_GROQ_PREMIUM_MODEL`.
- **BM25 almost never matched**: `plainto_tsquery` ANDs every word of a natural-language
  question. Switched to OR semantics with `ts_rank_cd`. The README's example question
  went from 0 to 2 hits in testing.
- A new SQLAlchemy engine (connection pool) was created per request and never disposed;
  engines and Qdrant clients are now shared.
- Embedding / reranking / Prophet / FinBERT inference ran on the event loop; it now runs off it.
- The API Dockerfile could not build (`uv sync` before `src/` existed), and
  `src.finsight.api.main` was not importable without the project installed.
- `ingest.py` forced `HF_HUB_OFFLINE=1`, which breaks the first model download on a fresh machine.
- Qdrant vector size was hard-coded to 1024; it now follows the embedding model and reports
  a clear error on mismatch (needed for the planned switch to bge-small).
- The web UI imported `@/lib/api`, which `.gitignore`'s `lib/` rule had kept out of the repo;
  the UI could not build. Also fixed the Next rewrite (it stripped `/api`) and the
  react-markdown v9 `className` prop.
- `make migrate` referenced Alembic, which was not configured; `make eval` imported modules
  that did not exist; the Airflow DAG fetched filings but never ingested them; `make ingest`
  defaulted to all 10 tickers instead of `SEC_TICKERS`.
- Guardrails rejected legitimate questions containing "disregard …", and redacted SEC CIKs
  and accession numbers as phone numbers.
- `.env.example` placeholders (`sk-ant-...`, `pk-lf-...`) were non-empty and so treated as
  real keys; `GROQ_API_KEY` was missing.
- LLM calls retried every exception (including 401s) on top of the SDKs' own retries, giving
  up to 9 attempts; requests were counted twice in metrics; two pricing tables disagreed.
- Dev tracing ignored `OTEL_EXPORTER_OTLP_ENDPOINT`; the default endpoint pointed at a
  collector that does not exist.
- HTTP metrics were labelled by raw path (unbounded cardinality); SSE errors leaked internal
  exception text.
- Nightly eval passed only `ANTHROPIC_API_KEY` and never seeded data.

### Security
- Upgraded the web UI from Next.js 15.1.0 / React 19.0.0 (critical advisories, including RSC
  remote code execution) to Next.js 16.5.3 / React 19.3.1; `npm audit` reports 0 vulnerabilities.
- `X-Forwarded-For` is only trusted when `TRUST_FORWARDED_FOR=true`, so the rate limiter can't be
  bypassed by spoofing it.

### Added
- Rate limiting, semantic caching and circuit breakers wired into the request path (they
  existed but were unused). The cache is partitioned by company, year and quarter, because
  embeddings rate "Apple revenue 2024" and "Apple revenue 2023" as near-identical. It only
  stores answers the critic verified.
- SSE progress events, `grounded` / `route` / `cached` response fields.
- `/ready` readiness endpoint (Postgres, Qdrant, Redis, ML service).
- Admin API: `GET /admin/stats`, `POST /admin/ingest` (background job), job status, behind
  `ADMIN_API_KEY`.
- Alembic setup and initial migration; shared `finsight.db` schema.
- Web UI: progress indicator, sources panel, verified/cached badges, stop button; web
  Dockerfile and compose service; web CI job (lint, type-check, build).
- RAGAS runs on the configured provider (Groq or OpenAI) with local embeddings;
  `run_eval.py` supports `--ticker`, `--judge`, `--min-answer-rate`.
- Tests: 60+ new unit tests for the fixed behaviour and an integration suite against live
  Postgres/Qdrant/Redis (`make test-integration`).

---

## [0.1.0] — 2026-05-31 — Phase 1 Initial Release

### Added

**Infrastructure**
- 6-service docker-compose stack: Postgres 16 (pgvector), Qdrant 1.12, Redis 7,
  Redpanda (Kafka-compat), FastAPI API service, FastAPI ML service
- Postgres exposed on host port 5433 to avoid conflict with system Postgres
- Single uvicorn worker (`--workers 1`) to avoid loading the 1.3 GB embedding
  model multiple times in memory

**Ingestion**
- Async SEC EDGAR fetcher using canonical `company_tickers.json` for CIK resolution
  and the modern `/Archives/edgar/data/` URL pattern
- Idempotent upsert: accession number is written to `processed_filings` only after
  full successful chunk upsert into both Postgres and Qdrant
- Hierarchical chunker with section-boundary awareness for 10-K/10-Q documents
- AAPL and MSFT indexed (~3,400 chunks); remaining 8 tickers deferred to Phase 2

**Retrieval**
- Hybrid retrieval pipeline: BM25 (Postgres tsvector) + dense (Qdrant) → RRF (k=60)
  → cross-encoder reranking → top-k
- Embedding model: `BAAI/bge-large-en-v1.5` (1024-dim); MPS on host, CPU in Docker
- Reranker: `BAAI/bge-reranker-large`
- Models loaded once at API startup via FastAPI lifespan (not per request)

**Agents**
- LangGraph `StateGraph` with nodes: router → agents (parallel) → synthesise → critic
- Parallel agent execution via `asyncio.gather`: research, analyst, sentiment, forecasting
- Critic loop with auto-pass at iteration 3 to prevent infinite loops
- `GraphState` (Pydantic BaseModel) carries full pipeline state

**LLM**
- OpenAI as primary provider: `gpt-4o-mini` (cheap tier) + `gpt-4o` (premium)
- Anthropic (`claude-haiku`, `claude-sonnet`) as optional fallback
- Tiered router: `TaskComplexity` enum routes to cheap or premium model
- Redis semantic cache with cosine similarity threshold
- Prompt-injection detection and financial disclaimer injection

**Observability**
- Structured JSON logging via structlog
- OpenTelemetry tracing with Langfuse Cloud integration (OTLP exporter)
- Prometheus metrics: retrieval latency histograms, request counters
- Request-ID middleware for end-to-end tracing

**Evaluation**
- RAGAS evaluation harness with 50-question dataset
- LLM-as-judge groundedness metric
- Harness is built and unit-tested; live run with published scores is deferred

### Known Constraints

- CPU embedding inside Docker on macOS (~60 s cold query latency)
- Only AAPL and MSFT are indexed in Phase 1
- End-to-end synthesis requires an OpenAI key with active billing credit
- Analyst, sentiment, and forecasting agents return empty results for most Phase 1 queries
- RAGAS evaluation has not been run against the live system

### Architecture Decisions

- [ADR-001](docs/adr/ADR-001-hybrid-rag-retrieval.md) — Hybrid RAG with RRF
- [ADR-002](docs/adr/ADR-002-langgraph-multi-agent.md) — LangGraph multi-agent orchestration
- [ADR-003](docs/adr/ADR-003-embedding-device-tradeoffs.md) — MPS on host, CPU in Docker
- [ADR-004](docs/adr/ADR-004-scope-reduction-two-tickers.md) — Two-ticker Phase 1 scope
- [ADR-005](docs/adr/ADR-005-cloud-langfuse-over-self-hosted.md) — Cloud Langfuse

---

[0.1.0]: https://github.com/<your-org>/finsight-ai/releases/tag/v0.1.0
