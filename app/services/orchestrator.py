from __future__ import annotations

from typing import Iterable, List

from app.agents.base import AgentArtifact
from app.agents.vector_agent import KnowledgeBaseAgent
from app.agents.web_agent import WebResearchAgent
from app.api.schemas import ChatMessage, ChatRequest, ChatResponse, Intent, ToolResult
from app.config import Settings
from app.services.intent_classifier import IntentClassifier
from app.services.openai_service import OpenAIService
from app.tools.vector_store import VectorStore
from app.tools.web_search import WebSearchTool

SYSTEM_PROMPT = """You are a helpful senior research assistant working inside a multi-agent system.
You will receive the user's question and supporting context snippets gathered by specialised tools.
Blend the context with your own understanding to create an accurate, well-structured answer.
Always cite the provided references inline using (source) notation, where source matches the provided reference identifiers.
If no useful context is available, say so briefly before answering with your general knowledge.
Keep responses concise but complete."""


class MultiAgentOrchestrator:
    """Coordinates intent classification, tool invocation, and final response generation."""

    def __init__(
        self,
        settings: Settings,
        openai_service: OpenAIService,
        intent_classifier: IntentClassifier,
        vector_store: VectorStore,
        web_tool: WebSearchTool,
    ):
        self._settings = settings
        self._openai = openai_service
        self._classifier = intent_classifier
        self._vector_agent = KnowledgeBaseAgent(vector_store)
        self._web_agent = WebResearchAgent(web_tool)

    async def handle_chat(self, request: ChatRequest) -> ChatResponse:
        top_k = request.top_k or self._settings.default_top_k
        history = request.history or []

        intent = await self._classifier.classify(request.query, history)
        agent_outputs: List[AgentArtifact] = []

        if intent in (Intent.KNOWLEDGE_BASE, Intent.MIXED):
            agent_outputs.extend(await self._vector_agent.run(request.query, top_k))

        if intent in (Intent.WEB, Intent.MIXED) or (intent == Intent.KNOWLEDGE_BASE and not agent_outputs):
            agent_outputs.extend(await self._web_agent.run(request.query, top_k))

        tool_results = [artifact.result for artifact in agent_outputs]
        answer = await self._compose_response(request.query, history, agent_outputs)

        return ChatResponse(
            answer=answer,
            intent=intent,
            model=self._openai.model,
            tool_results=tool_results,
        )

    async def _compose_response(
        self,
        query: str,
        history: Iterable[ChatMessage],
        artifacts: List[AgentArtifact],
    ) -> str:
        messages = [msg.model_dump() for msg in history]
        context_blocks = []

        for idx, artifact in enumerate(artifacts, start=1):
            context_blocks.append(f"[{idx}] ({artifact.result.tool}) {artifact.context}")

        context_section = "\n\n".join(context_blocks) if context_blocks else "No supporting context."
        user_message = f"{query.strip()}\n\nSupporting context:\n{context_section}"
        messages.append({"role": "user", "content": user_message})

        return await self._openai.generate_response(SYSTEM_PROMPT, messages)
