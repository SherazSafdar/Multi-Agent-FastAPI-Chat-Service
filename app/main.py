import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from app.api.routes import chat
from app.config import Settings, get_settings
from app.services.intent_classifier import IntentClassifier
from app.services.openai_service import OpenAIService
from app.services.orchestrator import MultiAgentOrchestrator
from app.tools.vector_store import VectorStore
from app.tools.web_search import WebSearchTool

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Run application startup and shutdown routines."""

    settings = get_settings()
    app.state.settings = settings

    vector_store: VectorStore | None = None
    try:
        openai_service = OpenAIService(settings)
        intent_classifier = IntentClassifier(openai_service)
        web_tool = WebSearchTool(settings)

        vector_store = VectorStore(settings, openai_service)
        await vector_store.open()
        await vector_store.healthcheck()

        orchestrator = MultiAgentOrchestrator(
            settings=settings,
            openai_service=openai_service,
            intent_classifier=intent_classifier,
            vector_store=vector_store,
            web_tool=web_tool,
        )
        app.state.orchestrator = orchestrator
        yield
    except Exception:
        logger.exception("Application startup failed")
        raise
    finally:
        if vector_store is not None:
            await vector_store.close()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Application factory used by ASGI servers and tests."""

    settings = settings or get_settings()
    app = FastAPI(
        title="Multi-Agent Chat Service",
        version="0.1.0",
        description="FastAPI-based multi-agent system leveraging OpenAI and Postgres.",
        lifespan=lifespan,
    )
    app.dependency_overrides[get_settings] = lambda: settings

    app.include_router(chat.router)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def root() -> str:
        """Serve a simple HTML landing page with links to API documentation."""

        return """
        <html>
            <head>
                <title>Multi-Agent Chat Service</title>
                <style>
                    body { font-family: Arial, sans-serif; margin: 3rem; color: #1f2933; }
                    h1 { color: #0b7285; }
                    a { color: #1864ab; text-decoration: none; }
                    a:hover { text-decoration: underline; }
                    code { background-color: #f1f5f9; padding: 0.2rem 0.4rem; border-radius: 4px; }
                    ul { line-height: 1.8; }
                    .card { max-width: 720px; padding: 1.5rem 2rem; border-radius: 8px; background-color: #f8fafc; box-shadow: 0 4px 12px rgba(15, 23, 42, 0.08); }
                </style>
            </head>
            <body>
                <div class="card">
                    <h1>Multi-Agent Chat Service</h1>
                    <p>Use this service to orchestrate OpenAI-powered chat agents with vector and web search tools.</p>
                    <h2>Quick Links</h2>
                    <ul>
                        <li><a href="/docs">Swagger UI &mdash; interactive API documentation</a></li>
                        <li><a href="/redoc">ReDoc &mdash; alternate API reference</a></li>
                    </ul>
                    <h2>Sample Request</h2>
                    <pre><code>POST /api/chat
{
  "query": "Summarize our onboarding workflow and include one fresh market insight.",
  "top_k": 3
}</code></pre>
                    <p>Need to seed the knowledge base? Run <code>uv run python scripts/ingest_pdf.py data/sample.pdf</code>.</p>
                </div>
            </body>
        </html>
        """

    return app


app = create_app()
