"""In-memory cosine-similarity search over precomputed text embeddings."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from .retrieval import Chunk


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector for each input text."""


@dataclass(frozen=True, slots=True)
class VectorHit:
    chunk: Chunk
    score: float


@dataclass(frozen=True, slots=True)
class InMemoryVectorIndex:
    """A small-data reference index; use a vector database for large corpora."""

    chunks: tuple[Chunk, ...]
    vectors: tuple[tuple[float, ...], ...]

    @classmethod
    def build(cls, chunks: Sequence[Chunk], embedder: Embedder) -> "InMemoryVectorIndex":
        if not chunks:
            return cls((), ())
        vectors = embedder.embed([chunk.text for chunk in chunks])
        if len(vectors) != len(chunks):
            raise ValueError("Embedder must return exactly one vector per chunk")
        dimensions = len(vectors[0])
        if dimensions == 0:
            raise ValueError("Embedding vectors cannot be empty")
        normalized: list[tuple[float, ...]] = []
        for vector in vectors:
            if len(vector) != dimensions:
                raise ValueError("All embedding vectors must have the same dimensions")
            if not all(math.isfinite(value) for value in vector):
                raise ValueError("Embedding vectors must contain only finite values")
            if math.sqrt(sum(value * value for value in vector)) == 0:
                raise ValueError("Embedding vectors cannot be zero vectors")
            normalized.append(tuple(float(value) for value in vector))
        return cls(tuple(chunks), tuple(normalized))

    def search(
        self, query: str, embedder: Embedder, limit: int = 5
    ) -> list[VectorHit]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        if not self.chunks:
            return []
        query_vectors = embedder.embed([query])
        if len(query_vectors) != 1:
            raise ValueError("Embedder must return exactly one query vector")
        query_vector = query_vectors[0]
        dimensions = len(self.vectors[0])
        if len(query_vector) != dimensions:
            raise ValueError("Query embedding dimensions do not match indexed vectors")
        if not all(math.isfinite(value) for value in query_vector):
            raise ValueError("Query embedding must contain only finite values")
        query_norm = math.sqrt(sum(value * value for value in query_vector))
        if query_norm == 0:
            raise ValueError("Query embedding cannot be a zero vector")
        hits = []
        for chunk, vector in zip(self.chunks, self.vectors, strict=True):
            vector_norm = math.sqrt(sum(value * value for value in vector))
            score = sum(a * b for a, b in zip(query_vector, vector, strict=True)) / (
                query_norm * vector_norm
            )
            hits.append(VectorHit(chunk, score))
        return sorted(
            hits, key=lambda hit: (-hit.score, hit.chunk.document_id, hit.chunk.chunk_index)
        )[:limit]
