from __future__ import annotations

from dataclasses import dataclass
from typing import List, Protocol

from app.api.schemas import ToolResult


@dataclass(slots=True)
class AgentArtifact:
    """Container for information returned by an agent tool."""

    context: str
    result: ToolResult


class Agent(Protocol):
    name: str

    async def run(self, query: str, top_k: int) -> List[AgentArtifact]:
        ...
