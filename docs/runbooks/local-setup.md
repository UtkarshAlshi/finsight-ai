# Local Setup — Bring-Up Guide

Step-by-step guide for cloning and running FinSight AI locally.

---

## Prerequisites

| Tool | Version | Notes |
|---|---|---|
| Docker Desktop | 4.x+ | Set memory to ≥ 8 GB (see below) |
| Python | 3.11.x | Exactly 3.11; the project pins `<3.12` |
| uv | latest | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| make | any | Pre-installed on macOS/Linux |

### Docker memory recommendation

The `api` container loads `bge-large-en-v1.5` (~1.3 GB) and
`bge-reranker-large` at startup. Combined with Postgres, Qdrant, Redis,
and Redpanda, the stack comfortably uses 6–7 GB at rest.

In Docker Desktop → Settings → Resources, set Memory to **8 GB minimum**.
Containers will OOM-kill silently at lower limits (see Troubleshooting).

---

## 1. Clone and install dependencies

```bash
git clone https://github.com/<your-org>/finsight-ai.git
cd finsight-ai
uv sync --all-extras
```

---

## 2. Configure environment

```bash
cp .env.example .env
```

Open `.env` and set the following. Keys marked **required** must be set
before running; optional keys can be left at their defaults.

| Variable | Required | Notes |
|---|---|---|
| `GROQ_API_KEY` | **One of these two** | Free tier at console.groq.com. When set, Groq (Llama 3.x) is used. |
| `OPENAI_API_KEY` | **One of these two** | Used when `GROQ_API_KEY` is blank. Needs active billing. |
| `SEC_EDGAR_USER_AGENT` | **Required** | Must be `"AppName contact@email.com"` per EDGAR policy. |
| `LANGFUSE_PUBLIC_KEY` | Optional | Get from Langfuse Cloud. Leave blank to disable tracing. |
| `LANGFUSE_SECRET_KEY` | Optional | Paired with the public key. |
| `LANGFUSE_HOST` | Optional | Default: `https://cloud.langfuse.com`. |
| `ANTHROPIC_API_KEY` | Optional | Only for the Anthropic fallback path. Leave **blank** otherwise — any non-empty value counts as a key. |
| `ADMIN_API_KEY` | Optional | Enables `/admin/stats` and `/admin/ingest` (send as `X-Admin-Key`). |
| `POSTGRES_DSN` | Pre-set | Default uses port 5433 (see note). |

> **Port 5433 note:** Postgres is exposed on host port 5433, not 5432,
> to avoid conflicts with a system Postgres installation. The `.env.example`
> already reflects this — do not change it unless you know your host port 5432 is free.

---

## 3. Start services

```bash
make up
```

Expected output: the 6 backend containers reach `healthy` and the `web`
container starts. The first `make up` builds the images (several minutes).

```
NAME                STATUS          PORTS
finsight-postgres   healthy         0.0.0.0:5433->5432/tcp
finsight-qdrant     healthy         0.0.0.0:6333-6334->6333-6334/tcp
finsight-redis      healthy         0.0.0.0:6379->6379/tcp
finsight-redpanda   healthy         0.0.0.0:19092->19092/tcp ...
finsight-api        healthy         0.0.0.0:8000->8000/tcp
finsight-ml         healthy         0.0.0.0:8001->8001/tcp
```

On first start the `api` container downloads the embedding and reranker
models (~2.5 GB) into the `hf_cache` volume and shows `(health: starting)`
for a few minutes. Later starts load them from the volume in ~30 s.

Check logs:

```bash
make logs
# or
docker compose logs -f api
```

---

## 4. Run database migrations

```bash
make migrate
```

This runs Alembic (`migrations/`) against the Postgres container and creates
the `document_chunks` table and its BM25 (GIN/tsvector) index. Expect ~2 s.
It is idempotent and safe on databases created by older versions.

---

## 5. Seed the vector store

```bash
make ingest
```

This runs `scripts/seed_qdrant.py` for the tickers in `SEC_TICKERS`
(`.env.example`: AAPL and MSFT) and prints a per-ticker summary.

**Expected runtime:** 10–20 minutes on Apple Silicon (MPS), longer on Intel CPU.
The seed script runs on the host (not inside Docker), so it uses MPS when available.

Progress is logged per filing. The script is idempotent — re-running skips
already-processed filings.

To seed additional tickers:

```bash
uv run python scripts/seed_qdrant.py --ticker GOOGL --ticker META
```

Or, with `ADMIN_API_KEY` set, trigger it on the running API:

```bash
curl -s -X POST http://localhost:8000/admin/ingest \
  -H "X-Admin-Key: $ADMIN_API_KEY" -H "Content-Type: application/json" \
  -d '{"tickers": ["GOOGL"]}'
# → {"job_id": "...", "status": "queued", ...}; poll GET /admin/ingest/<job_id>
```

---

## 6. First query

```bash
curl -s -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What were Apple'\''s main revenue drivers in fiscal 2023?", "stream": false}' \
  | python3 -m json.tool
```

**Expected cold latency: ~60 s.** This includes:
- BM25 search on Postgres
- Dense vector search on Qdrant (CPU embedding of the query)
- RRF fusion + cross-encoder reranking
- LLM draft + groundedness check (Groq or OpenAI)

Subsequent semantically-equivalent queries about the same company and period
hit the Redis semantic cache and return in < 1 s (`"cached": true`).

The response also reports `"grounded"` (the critic verified every claim
against the retrieved excerpts) and `"route"` (which agents ran).

---

## 7. Verify health endpoints

```bash
curl http://localhost:8000/health          # api liveness
make ready                                 # api readiness: postgres, qdrant, redis, ml
curl http://localhost:8001/health          # ml service
curl http://localhost:6333/healthz         # qdrant (browser-friendly)
```

---

## 8. Web UI

`make up` also starts the Next.js chat UI at http://localhost:3000. It shows
pipeline progress while a query runs, then the answer with its sources.

For UI development with hot reload (API running on :8000):

```bash
make web-install
make web-dev        # http://localhost:3000, proxies /api/* to BACKEND_URL (default :8000)
```

---

## 9. Evaluation

```bash
make eval    # RAGAS + LLM judge over the AAPL/MSFT questions → docs/eval_reports/
```

RAGAS uses the same provider as the app (Groq or OpenAI) as its judge LLM and
the local embedding model, so it works on the free Groq tier.

---

## Troubleshooting

### Port 5432 conflict

If `make up` fails with a Postgres bind error:

```
Error: Bind for 0.0.0.0:5432 failed: port is already allocated
```

The host port is already 5433 in `docker-compose.yml`, so this should not
happen. If it does, check whether an older version of this repo is running:

```bash
docker compose ps
docker compose down
```

### OOM kill on api container

Symptom: `api` container exits with code 137 immediately after models start loading.

Cause: Docker Desktop memory limit is too low. The bge-large model alone is ~1.3 GB;
the full api container needs ~3 GB.

Fix: Docker Desktop → Settings → Resources → Memory → set to ≥ 8 GB, then restart.

### OpenAI quota errors

Symptom: query returns an error like `openai.RateLimitError: You exceeded your current quota`.

Cause: The `OPENAI_API_KEY` does not have active billing credit.

Fix: Add a payment method and a small credit ($5–$10) at platform.openai.com.
The retrieval path (steps 1–4 in the query pipeline) works without the key;
only LLM synthesis (steps 5–7) requires it.

### Qdrant collection not found

Symptom: `qdrant_client.http.exceptions.UnexpectedResponse: 404 Not Found`

Cause: `make ingest` has not completed.

Fix: Run `make migrate` then `make ingest`. The collection is created during
the first ingest run, sized to the embedding model's dimension.

### Embedding dimension mismatch

Symptom: ingest fails with `stores 1024-dim vectors but the embedding model produces 384-dim vectors`.

Cause: `EMBEDDING_MODEL` was changed (e.g. to `bge-small-en-v1.5`) after data was ingested.

Fix: `uv run python scripts/seed_qdrant.py --reset` to re-ingest with the new model.

### Answers never include sentiment or forecasts

Check `make ready`: if `ml_service` is not ok, the API cannot reach the ML
container (`ML_SERVICE_URL`, `http://ml:8001` inside compose). The agents
degrade gracefully, so answers still come back — just without ML enrichment.
Forecast history currently covers AAPL, MSFT and GOOGL.

### Groq "model not found"

Groq serves open-weight models only. Set `LLM_GROQ_CHEAP_MODEL` /
`LLM_GROQ_PREMIUM_MODEL` (defaults: `llama-3.1-8b-instant`, `llama-3.3-70b-versatile`)
— not the OpenAI `LLM_CHEAP_MODEL` names.

### Langfuse traces not appearing

Symptom: No traces visible in Langfuse Cloud.

Cause: `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` are not set, or point
to the wrong project.

The system works without Langfuse — tracing is best-effort and failures are
logged at WARN level only. Check `docker compose logs api | grep langfuse`.
