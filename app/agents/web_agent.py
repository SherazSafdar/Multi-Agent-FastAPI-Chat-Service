from __future__ import annotations

from typing import List

from app.agents.base import Agent, AgentArtifact
from app.api.schemas import ToolResult
from app.tools.web_search import WebSearchResult, WebSearchTool


class WebResearchAgent(Agent):
    name = "web_search"

    def __init__(self, tool: WebSearchTool):
        self._tool = tool

    async def run(self, query: str, top_k: int) -> List[AgentArtifact]:
        results = await self._tool.search(query, max_results=top_k)
        artifacts: List[AgentArtifact] = []

        for idx, item in enumerate(results, start=1):
            reference = item.url or f"result-{idx}"
            context = f"Title: {item.title}\nURL: {item.url}\nSnippet: {item.snippet}"
            artifacts.append(
                AgentArtifact(
                    context=context,
                    result=ToolResult(
                        tool=self.name,
                        summary=item.snippet[:200] + ("..." if len(item.snippet) > 200 else ""),
                        reference=reference,
                    ),
                )
            )

        return artifacts
