#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import psycopg
from pgvector.psycopg import Vector, register_vector_async
from pypdf import PdfReader

from app.config import Settings
from app.services.openai_service import OpenAIService


def chunk_text(text: str, max_chars: int = 1200, overlap: int = 200) -> List[str]:
    """Split long text into overlapping chunks suitable for embeddings."""

    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks: List[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + max_chars)
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = max(end - overlap, start + max_chars)

    return chunks


def load_pdf_text(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


async def generate_embeddings(openai_service: OpenAIService, chunks: List[str]) -> List[List[float]]:
    if not chunks:
        return []
    return await openai_service.embed_texts(chunks)


async def upsert_chunks(
    settings: Settings,
    document_id: str,
    source: str,
    chunks: List[str],
    embeddings: List[List[float]],
) -> None:
    if not chunks:
        return

    async with await psycopg.AsyncConnection.connect(settings.database_url) as conn:
        async with conn.cursor() as cur:
            await cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        await conn.commit()
        await register_vector_async(conn)
        async with conn.cursor() as cur:
            await cur.execute(
                """
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id SERIAL PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    content TEXT NOT NULL,
                    embedding vector(1536) NOT NULL,
                    UNIQUE (document_id, chunk_id)
                )
                """
            )
            await cur.execute(
                """
                CREATE INDEX IF NOT EXISTS document_chunks_embedding_idx
                ON document_chunks
                USING hnsw (embedding vector_cosine_ops)
                """
            )

            for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings, strict=True), start=1):
                chunk_id = f"{idx:04d}"
                await cur.execute(
                    """
                    INSERT INTO document_chunks (document_id, chunk_id, source, content, embedding)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (document_id, chunk_id)
                    DO UPDATE SET content = EXCLUDED.content,
                                  embedding = EXCLUDED.embedding,
                                  source = EXCLUDED.source
                    """,
                    (document_id, chunk_id, source, chunk, Vector(embedding)),
                )

        await conn.commit()


async def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest a PDF into the Postgres vector store.")
    parser.add_argument("pdf", type=Path, help="Path to the PDF file to ingest.")
    parser.add_argument(
        "--document-id",
        type=str,
        default=None,
        help="Optional document identifier. Defaults to the PDF filename stem.",
    )
    args = parser.parse_args()

    pdf_path: Path = args.pdf
    if not pdf_path.exists():
        raise FileNotFoundError(f"{pdf_path} does not exist.")

    settings = Settings()
    document_id = args.document_id or pdf_path.stem
    source = str(pdf_path)

    openai_service = OpenAIService(settings)
    text = load_pdf_text(pdf_path)
    chunks = chunk_text(text)
    embeddings = await generate_embeddings(openai_service, chunks)
    await upsert_chunks(settings, document_id, source, chunks, embeddings)
    print(f"Ingested {len(chunks)} chunks from {pdf_path} into Postgres.")


if __name__ == "__main__":
    asyncio.run(main())
