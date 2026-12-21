.PHONY: up down install fmt lint check test test-unit test-integration test-cov migrate ingest \
	eval ready web-install web-dev web-build logs shell clean

# ── Infrastructure ────────────────────────────────────────────
up:
	docker compose up -d
	@echo "Waiting for services to be healthy..."
	@sleep 5
	docker compose ps

down:
	docker compose down

# ── Development ───────────────────────────────────────────────
install:
	uv sync --all-extras

fmt:
	uv run ruff format src/ tests/
	uv run ruff check --fix src/ tests/

lint:
	uv run ruff check src/ tests/
	uv run mypy src/finsight/

check: lint
	uv run pytest tests/unit/ -m "not slow" --tb=short

# ── Testing ───────────────────────────────────────────────────
test:
	uv run pytest tests/ -m "not eval" -v

test-unit:
	uv run pytest tests/unit/ -v

test-integration:
	uv run pytest tests/integration/ -v -m integration

test-cov:
	uv run pytest tests/unit/ --cov=src/finsight --cov-report=html --cov-report=term-missing

# ── Database ──────────────────────────────────────────────────
migrate:
	uv run alembic upgrade head

# ── Data & Seeding ────────────────────────────────────────────
ingest:
	uv run python scripts/seed_qdrant.py

# ── Evaluation ────────────────────────────────────────────────
# Phase 1 ingests AAPL + MSFT only; questions about other tickers can only score 0.
eval:
	uv run python scripts/run_eval.py --ticker AAPL --ticker MSFT --judge

# ── Web UI ────────────────────────────────────────────────────
web-install:
	cd web && npm ci

web-dev:
	cd web && npm run dev

web-build:
	cd web && npm run lint && npm run type-check && npm run build

# ── Helpers ───────────────────────────────────────────────────
ready:
	@curl -s http://localhost:8000/ready | python3 -m json.tool

logs:
	docker compose logs -f api ml

shell:
	docker compose exec api bash

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; true
	find . -name "*.pyc" -delete
	rm -rf .mypy_cache .ruff_cache .pytest_cache htmlcov .coverage
