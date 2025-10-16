from __future__ import annotations

from typing import Iterable, List, Mapping, Sequence

from openai import AsyncOpenAI

from app.config import Settings


class OpenAIService:
    """Thin async wrapper around the OpenAI Python client."""

    def __init__(self, settings: Settings):
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY environment variable is missing.")

        client_kwargs = {"api_key": settings.openai_api_key}
        if settings.openai_api_base_url:
            client_kwargs["base_url"] = settings.openai_api_base_url

        self._settings = settings
        self._client = AsyncOpenAI(**client_kwargs)

    @property
    def model(self) -> str:
        return self._settings.openai_model

    @property
    def embedding_model(self) -> str:
        return self._settings.openai_embedding_model

    async def embed_text(self, text: str) -> List[float]:
        """Create a single embedding vector for the supplied text."""

        response = await self._client.embeddings.create(
            model=self.embedding_model,
            input=[text],
        )
        return response.data[0].embedding

    async def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        """Create embeddings for a sequence of texts."""

        response = await self._client.embeddings.create(
            model=self.embedding_model,
            input=list(texts),
        )
        return [item.embedding for item in response.data]

    async def classify_intent(self, system_prompt: str, user_prompt: str) -> str:
        """Use the chat model to classify an intent."""

        response = await self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
        )
        return (response.choices[0].message.content or "").strip()

    async def generate_response(
        self,
        system_prompt: str,
        messages: Iterable[Mapping[str, str]],
        temperature: float = 0.2,
    ) -> str:
        """Generate a chat completion using the supplied prompt and messages."""

        payload = [{"role": "system", "content": system_prompt}, *messages]
        response = await self._client.chat.completions.create(
            model=self.model,
            messages=payload,
            temperature=temperature,
        )
        return (response.choices[0].message.content or "").strip()
