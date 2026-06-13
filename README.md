# OLXopt

A personal, self-hosted tool that scans **OLX.pt** second-hand listings, builds
**multimodal embeddings from each listing's images + description**, predicts a
**fair market price**, and surfaces **underpriced opportunities**.

Unlike existing deal finders (which feed listing *text* to an LLM and emit a
vibe label), OLXopt trains a price model on
`image_embedding ⊕ text_embedding ⊕ structured_features` and ranks deals by the
**residual** — how far an asking price sits below the model's predicted range.

> ⚠️ Personal-use tool. Prefer the official OLX API where available. Respect each
> marketplace's Terms of Service and rate limits. Do not redistribute scraped data.

## How it works

```
Ingestion adapter (OLX API · scraper fallback)
  → Postgres + pgvector (listings, images, embeddings, opportunities)
  → Embedding pipeline (image + text → fused vector)
  → LightGBM quantile price model (P10 / P50 / P90, self-supervised on asking price)
  → Opportunity scorer (residual z-score)
  → FastAPI  →  Next.js UI  +  alerts (ntfy)
```

A listing whose asking price falls **below the model's P10** for comparable items
is flagged as underpriced. See `/root/.claude/plans/...` (the design doc) for the
full rationale, the cold-start strategy, and the roadmap.

## Quick start

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), Docker.

```bash
# 1. Install core deps (fast). Add --extra ml for the embedding models, --extra api for the server.
uv sync --extra dev

# 2. Start Postgres + pgvector
docker compose up -d

# 3. Configure
cp .env.example .env   # edit as needed

# 4. Initialise the database schema (creates the pgvector extension + tables)
uv run olxopt db init

# 5. Run the tests (offline — no network/models required)
uv run pytest
```

### The pipeline (CLI)

```bash
uv run olxopt ingest --category electronics --max 500   # fetch + store listings + images
uv run olxopt embed                                     # image + text → fused vectors (needs --extra ml)
uv run olxopt train                                     # fit the LightGBM quantile price model
uv run olxopt score                                     # write opportunities table
uv run olxopt score --show 20                            # print the top 20 underpriced listings
uv run olxopt serve                                     # FastAPI read API (needs --extra api)
```

## Repository layout

```
packages/core/olxopt/   Python package (ingestion, embeddings, pricing, scoring, API, CLI)
apps/web/               Next.js frontend (Phase 2)
docker-compose.yml      Postgres + pgvector
```

## Status

Phase 0 (scaffolding) and Phase 1 (end-to-end vertical slice) are under active
development. Wallapop / Standvirtual / Vinted adapters are future work.
