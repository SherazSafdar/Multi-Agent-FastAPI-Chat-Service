from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import List

from duckduckgo_search import DDGS

from app.config import Settings


@dataclass(slots=True)
class WebSearchResult:
    title: str
    url: str
    snippet: str


class WebSearchTool:
    """Wrapper around DuckDuckGo Search with async interface."""

    def __init__(self, settings: Settings):
        self._settings = settings

    async def search(self, query: str, max_results: int | None = None) -> List[WebSearchResult]:
        limit = max_results or self._settings.max_search_results

        def _run_search() -> List[WebSearchResult]:
            with DDGS() as ddgs:
                raw_results = ddgs.text(
                    query,
                    region=self._settings.duckduckgo_region,
                    safesearch="moderate",
                    max_results=limit,
                )
                return [
                    WebSearchResult(
                        title=item.get("title", ""),
                        url=item.get("href", ""),
                        snippet=item.get("body", "").strip(),
                    )
                    for item in raw_results
                ]

        return await asyncio.to_thread(_run_search)
