"""Persistent local Qdrant storage for RAG chunks.

Embedded local mode is intended for a single application process. Use a Qdrant
server for concurrent or multi-replica deployments.
"""
from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any

from .retrieval import Chunk

_NAMESPACE = uuid.UUID("5f27c2ca-7a42-4fd2-9c45-0b1b930e4c22")


class QdrantChunkStore:
    def __init__(self, path: str = ".qdrant", collection: str = "knowledge_base", client: Any = None):
        if client is None:
            try:
                from qdrant_client import QdrantClient
            except ImportError as exc:
                raise RuntimeError('Install with: pip install -e ".[rag]"') from exc
            client = QdrantClient(path=path)
        self.client = client
        self.collection = collection

    def _exists(self) -> bool:
        return self.collection in {item.name for item in self.client.get_collections().collections}

    def ensure_collection(self, dimensions: int) -> None:
        from qdrant_client.http import models
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        if not self._exists():
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=models.VectorParams(size=dimensions, distance=models.Distance.COSINE),
            )
            return
        configured = self.client.get_collection(self.collection).config.params.vectors
        if isinstance(configured, dict):
            configured = next(iter(configured.values()))
        if configured.size != dimensions:
            raise ValueError("Embedding dimensions do not match the existing Qdrant collection")

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> int:
        from qdrant_client.http import models
        if len(chunks) != len(vectors):
            raise ValueError("Provide exactly one vector per chunk")
        if not chunks:
            return 0
        dimensions = len(vectors[0])
        if any(len(vector) != dimensions or dimensions == 0 for vector in vectors):
            raise ValueError("All vectors must have the same non-zero dimensions")
        self.ensure_collection(dimensions)
        points = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            points.append(models.PointStruct(
                id=str(uuid.uuid5(_NAMESPACE, f"{chunk.document_id}:{chunk.chunk_index}")),
                vector=list(vector),
                payload={"document_id": chunk.document_id, "chunk_index": chunk.chunk_index,
                         "text": chunk.text, "source": chunk.source},
            ))
        self.client.upsert(collection_name=self.collection, points=points, wait=True)
        return len(points)

    @staticmethod
    def _to_chunk(payload: dict) -> Chunk:
        return Chunk(payload["document_id"], payload["chunk_index"], payload["text"], payload["source"])

    def all_chunks(self) -> list[Chunk]:
        if not self._exists():
            return []
        records, _ = self.client.scroll(
            collection_name=self.collection, limit=10000, with_payload=True, with_vectors=False
        )
        return [self._to_chunk(row.payload) for row in records]

    def search(self, vector: Sequence[float], limit: int = 20) -> list[tuple[Chunk, float]]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        if not self._exists():
            return []
        result = self.client.query_points(
            collection_name=self.collection, query=list(vector), limit=limit, with_payload=True
        )
        return [(self._to_chunk(point.payload), float(point.score)) for point in result.points]
