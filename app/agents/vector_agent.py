from __future__ import annotations

from typing import List

from app.agents.base import Agent, AgentArtifact
from app.api.schemas import ToolResult
from app.tools.vector_store import VectorStore


class KnowledgeBaseAgent(Agent):
    name = "vector_search"

    def __init__(self, store: VectorStore):
        self._store = store

    async def run(self, query: str, top_k: int) -> List[AgentArtifact]:
        documents = await self._store.similarity_search(query, top_k)
        artifacts: List[AgentArtifact] = []

        for doc in documents:
            reference = f"{doc.source}#chunk-{doc.chunk_id}"
            summary = doc.content.strip()
            context = f"Source: {reference}\nRelevance: {doc.score:.3f}\nContent:\n{summary}"
            artifacts.append(
                AgentArtifact(
                    context=context,
                    result=ToolResult(
                        tool=self.name,
                        summary=summary[:200] + ("..." if len(summary) > 200 else ""),
                        reference=reference,
                    ),
                )
            )

        return artifacts
