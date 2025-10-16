from __future__ import annotations

from typing import Iterable

from app.api.schemas import ChatMessage, Intent
from app.services.openai_service import OpenAIService

INTENT_SYSTEM_PROMPT = """You are an intent classifier for a multi-agent assistant.
Your job is to read the most recent user question along with conversation context
and respond with exactly one of the following intents:

- knowledge_base : when the question can be answered from an internal PDF-based knowledge base.
- web : when the user needs up-to-date or external information from the web.
- mixed : when both internal knowledge and web context would help the user.

Respond with just the intent keyword in lowercase (knowledge_base, web, or mixed)."""


class IntentClassifier:
    """LLM-powered classifier that determines which agent(s) should be invoked."""

    def __init__(self, openai_service: OpenAIService):
        self._openai = openai_service

    async def classify(self, query: str, history: Iterable[ChatMessage] | None = None) -> Intent:
        user_prompt = f"Question: {query.strip()}"
        if history:
            serialized = "\n".join(f"{msg.role}: {msg.content}" for msg in history)
            user_prompt = f"Conversation:\n{serialized}\n\n{user_prompt}"

        intent_text = await self._openai.classify_intent(INTENT_SYSTEM_PROMPT, user_prompt)
        normalized = intent_text.strip().lower()
        if normalized not in {item.value for item in Intent}:
            return Intent.MIXED
        return Intent(normalized)
