## Multi-Agent FastAPI Chat Service

FastAPI application that orchestrates multiple OpenAI-backed agents. Each request is routed through an intent classifier that decides whether to query the local PDF knowledge base, perform a live web search, or blend both before drafting a final response with inline citations.

### Features
- Intent-aware multi-agent orchestration (knowledge base, web, mixed)
- Vector search over Postgres + pgvector seeded from `data/sample.pdf`
- DuckDuckGo-powered web search tool
- Docker Compose stack for API + Postgres
- Dependency management with [uv](https://github.com/astral-sh/uv)

---

## 1. Prerequisites

- Python 3.12+
- [uv](https://github.com/astral-sh/uv) (install with `curl -LsSf https://astral.sh/uv/install.sh | sh`)
- OpenAI API key with access to the chat and embedding models in `pyproject.toml`

Copy the sample environment file and fill in your secrets:

```bash
cp .env.example .env
```

Key variables:

| Variable | Description |
| --- | --- |
| `OPENAI_API_KEY` | Required for embeddings and chat completions |
| `DATABASE_URL` | Defaults to `postgresql://postgres:postgres@localhost:5432/multiagent` |
| `OPENAI_MODEL` | Chat model (default `gpt-4o-mini`) |
| `OPENAI_EMBEDDING_MODEL` | Embedding model (default `text-embedding-3-small`) |

---

## 2. Local Development with uv

Install dependencies and sync the virtual environment:

```bash
uv sync
```

Start a Postgres instance (either via Docker Compose below or your own). Then run the API:

```bash
uv run uvicorn app.main:app --reload
```

Seed the vector store with the bundled PDF (run after Postgres is ready):

```bash
uv run python scripts/ingest_pdf.py data/sample.pdf
```

---

## 3. Docker Compose Stack

Build and start the API + Postgres services:

```bash
docker compose up --build
```

In another terminal, ingest the sample PDF into the Postgres container (reuses the API image with your `.env` values):

```bash
docker compose run --rm api uv run python scripts/ingest_pdf.py data/sample.pdf
```

The API will be reachable at http://localhost:8000 and Postgres at localhost:5432.

---

## 4. API Usage

- **Endpoint:** `POST /api/chat`
- **Request body:**

```json
{
  "query": "How should the assistant research ideas using the knowledge base?",
  "top_k": 3,
  "history": [
    {"role": "user", "content": "You're helping me plan a research workflow."}
  ]
}
```

- **Response body:**

```json
{
  "answer": "Your summarized response with inline citations like (data/sample.pdf#chunk-0001).",
  "intent": "mixed",
  "model": "gpt-4o-mini",
  "tool_results": [
    {
      "tool": "vector_search",
      "summary": "Sample Knowledge Base for Multi-Agent Assistant...",
      "reference": "data/sample.pdf#chunk-0001"
    },
    {
      "tool": "web_search",
      "summary": "Latest snippet from DuckDuckGo...",
      "reference": "https://example.com/article"
    }
  ]
}
```

Swagger UI is available at http://localhost:8000/docs.

---

## 5. Sample Questions

- How can the assistant blend internal guidance with a recent market trend to propose a productivity plan?
- Which onboarding policies are covered in the knowledge base, and what follow-up steps should a new hire take?
- Compare our internal collaboration tips with fresh web insights published in the last year.
- Identify conflicting data between the PDF recommendations and external sources and suggest next actions.

---

## 6. Project Layout

```
app/
  api/            # FastAPI routers & schemas
  agents/         # Tool-specific agent wrappers
  services/       # Orchestrator, OpenAI integration, intent classifier
  tools/          # Vector store and web search adapters
data/sample.pdf   # Example knowledge base document
scripts/ingest_pdf.py
```

---

## 7. Tips & Maintenance

- Validate imports after edits: `uv run python -m compileall app`
- Purge and re-ingest documents whenever the PDF corpus changes.
- Adjust `Settings` defaults in `app/config.py` for pool sizes, search limits, etc.
- Extend the orchestrator by adding new agent classes under `app/agents/` and wiring them in `app/services/orchestrator.py`.

Enjoy building on top of the multi-agent starter!
