"""Local Ollama provider using its HTTP API; no hosted API key or SDK required."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from urllib.request import Request, urlopen

from .providers import GenerationResult


class OllamaProvider:
    def __init__(
        self,
        model: str | None = None,
        embedding_model: str | None = None,
        base_url: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.model = model or os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
        self.embedding_model = embedding_model or os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout

    def _post(self, path: str, payload: dict) -> dict:
        request = Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        result = self._post("/api/embed", {"model": self.embedding_model, "input": list(texts)})
        vectors = result.get("embeddings", [])
        if len(vectors) != len(texts):
            raise RuntimeError("Ollama returned an unexpected number of embeddings")
        return [[float(value) for value in vector] for vector in vectors]

    def generate(self, system_prompt: str, user_prompt: str) -> GenerationResult:
        result = self._post(
            "/api/chat",
            {
                "model": self.model,
                "stream": False,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
        )
        usage = result
        return GenerationResult(
            text=result.get("message", {}).get("content", ""),
            model=result.get("model", self.model),
            input_tokens=usage.get("prompt_eval_count"),
            output_tokens=usage.get("eval_count"),
        )
