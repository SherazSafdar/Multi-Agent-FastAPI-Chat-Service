from __future__ import annotations

from dataclasses import dataclass
from typing import List

from pgvector.psycopg import Vector, register_vector_async
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.config import Settings
from app.services.openai_service import OpenAIService


@dataclass(slots=True)
class VectorDocument:
    document_id: str
    chunk_id: str
    content: str
    source: str
    score: float


class VectorStore:
    """Handles similarity search against the Postgres vector store."""

    def __init__(self, settings: Settings, openai_service: OpenAIService):
        self._settings = settings
        self._openai = openai_service
        self._pool = AsyncConnectionPool(
            conninfo=settings.database_url,
            min_size=1,
            max_size=settings.database_pool_size,
            configure=self._on_connect,
            open=False,
        )

    async def open(self) -> None:
        await self._pool.open(wait=True)

    async def close(self) -> None:
        await self._pool.close()

    async def _on_connect(self, connection) -> None:  # type: ignore[no-untyped-def]
        await connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
        await connection.commit()
        await register_vector_async(connection)
        connection.row_factory = dict_row

    async def healthcheck(self) -> None:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute("SELECT 1")

    async def similarity_search(self, query: str, top_k: int) -> List[VectorDocument]:
        embedding = Vector(await self._openai.embed_text(query))

        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT
                        document_id,
                        chunk_id,
                        content,
                        source,
                        1 - (embedding <=> %s) AS score
                    FROM document_chunks
                    ORDER BY embedding <=> %s
                    LIMIT %s
                    """,
                    (embedding, embedding, top_k),
                )
                rows = await cur.fetchall()

        return [
            VectorDocument(
                document_id=row["document_id"],
                chunk_id=row["chunk_id"],
                content=row["content"],
                source=row["source"],
                score=float(row["score"]),
            )
            for row in rows
        ]
