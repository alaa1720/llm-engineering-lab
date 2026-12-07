"""Optional OpenAI provider adapter using the official Python SDK."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class GenerationResult:
    text: str
    model: str
    input_tokens: int | None
    output_tokens: int | None


class OpenAIProvider:
    """Small adapter around the OpenAI Responses and Embeddings APIs.

    The SDK is an optional dependency and the client can be injected for tests.
    API credentials are read from OPENAI_API_KEY; never hard-code or log them.
    """

    def __init__(
        self,
        model: str | None = None,
        embedding_model: str | None = None,
        client: Any | None = None,
    ) -> None:
        self.model = model or os.getenv("OPENAI_MODEL")
        self.embedding_model = embedding_model or os.getenv(
            "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
        )
        if not self.model:
            raise ValueError("Set OPENAI_MODEL to an available model name")
        if client is None:
            if not os.getenv("OPENAI_API_KEY"):
                raise ValueError("Set OPENAI_API_KEY before using the OpenAI provider")
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError(
                    'Install the provider extra with: pip install -e ".[openai]"'
                ) from exc
            client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self._client = client

    def generate(self, system_prompt: str, user_prompt: str) -> GenerationResult:
        """Generate one non-streaming answer and return usage metadata when available."""
        response = self._client.responses.create(
            model=self.model,
            instructions=system_prompt,
            input=user_prompt,
            store=False,
        )
        usage = getattr(response, "usage", None)
        return GenerationResult(
            text=response.output_text,
            model=getattr(response, "model", self.model),
            input_tokens=getattr(usage, "input_tokens", None),
            output_tokens=getattr(usage, "output_tokens", None),
        )

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Create one embedding per input, preserving the original input order."""
        if not texts:
            return []
        response = self._client.embeddings.create(
            model=self.embedding_model,
            input=list(texts),
        )
        rows = sorted(response.data, key=lambda row: row.index)
        if len(rows) != len(texts):
            raise RuntimeError("Embedding provider returned an unexpected number of vectors")
        return [list(row.embedding) for row in rows]
