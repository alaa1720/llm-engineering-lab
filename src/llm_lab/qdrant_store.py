"""Persistent local Qdrant storage for RAG chunks.

Local embedded mode is intended for a single application process. Use a Qdrant
server for concurrent/multi-replica deployments.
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

    def ensure_collection(self, dimensions: int) -> None:
        from qdrant_client.http import models

        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        names = {item.name for item in self.client.get_collections().collections}
        if self.collection not in names:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=models.VectorParams(size=dimensions, distance=models.Distance.COSINE),
            )
            return
        info = self.client.get_collection(self.collection)
        configured = info.config.params.vectors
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
            point_id = str(uuid.uuid5(_NAMESPACE, f"{chunk.document_id}:{chunk.chunk_index}"))
            points.append(models.PointStruct(
                id=point_id,
                vector=list(vector),
                payload={
                    "document_id": chunk.document_id,
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                    "source": chunk.source,
                },
            ))
        self.client.upsert(collection_name=self.collection, points=points, wait=True)
        return len(points)

    def all_chunks(self) -> list[Chunk]:
        if self.collection not in {item.name for item in self.client.get_collections().collections}:
            return []
        records, _ = self.client.scroll(
            collection_name=self.collection, limit=10000, with_payload=True, with_vectors=False
        )
        return [
            Chunk(
                document_id=row.payload["document_id"],
                chunk_index=row.payload["chunk_index"],
                text=row.payload["text"],
                source=row.payload["source"],
            )
            for row in records
        ]

    def search(self, vector: Sequence[float], limit: int = 20) -> list[tuple[Chunk, float]]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        if self.collection not in {item.name for item in self.client.get_collections().collections}:
            return []
        result = self.client.query_points(
            collection_name=self.collection, query=list(vector), limit=limit, with_payload=True
        )
        return [
            (
                Chunk(
                    document_id=point.payload["document_id"],
                    chunk_index=point.payload["chunk_index"],
                    text=point.payload["text"],
                    source=point.payload["source"],
                ),
                float(point.score),
            )
            for point in result.points
        ]
