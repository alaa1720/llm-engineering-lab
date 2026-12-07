"""Hybrid retrieval with reciprocal-rank fusion and an explicit reranking stage."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .retrieval import Chunk, SearchHit, search
from .vector_search import Embedder, InMemoryVectorIndex, VectorHit


@dataclass(frozen=True, slots=True)
class HybridHit:
    chunk: Chunk
    score: float
    rerank_score: float


def _chunk_from_hit(hit: object) -> Chunk:
    """Accept standard hit objects and (chunk, score) tuples from vector stores."""
    if isinstance(hit, tuple) and len(hit) == 2 and isinstance(hit[0], Chunk):
        return hit[0]
    chunk = getattr(hit, "chunk", None)
    if not isinstance(chunk, Chunk):
        raise TypeError("Retrieval results must contain a Chunk")
    return chunk


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[object]], *, k: int = 60
) -> list[tuple[Chunk, float]]:
    """Fuse ranked results without assuming lexical and vector scores are comparable."""
    if k <= 0:
        raise ValueError("k must be positive")
    scores: dict[tuple[str, int], tuple[Chunk, float]] = {}
    for ranked in ranked_lists:
        for rank, hit in enumerate(ranked, start=1):
            chunk = _chunk_from_hit(hit)
            key = (chunk.document_id, chunk.chunk_index)
            previous = scores.get(key, (chunk, 0.0))
            scores[key] = (chunk, previous[1] + 1.0 / (k + rank))
    return sorted(
        scores.values(),
        key=lambda row: (-row[1], row[0].document_id, row[0].chunk_index),
    )


def lexical_rerank(query: str, chunks: Sequence[Chunk]) -> list[tuple[Chunk, float]]:
    """Dependency-free relevance reranker used for local development and tests."""
    terms = set(query.casefold().split())
    ranked = []
    for chunk in chunks:
        words = set(chunk.text.casefold().split())
        ranked.append((chunk, len(terms & words) / max(len(terms), 1)))
    return sorted(
        ranked, key=lambda row: (-row[1], row[0].document_id, row[0].chunk_index)
    )


def hybrid_search(
    chunks: Sequence[Chunk],
    query: str,
    vector_index: InMemoryVectorIndex,
    embedder: Embedder,
    *,
    limit: int = 5,
    candidate_limit: int = 20,
) -> list[HybridHit]:
    """Combine lexical and dense candidates, fuse ranks, then rerank the shortlist."""
    if limit <= 0 or candidate_limit <= 0:
        raise ValueError("limit and candidate_limit must be positive")
    lexical_hits: list[SearchHit] = search(list(chunks), query, candidate_limit)
    dense_hits: list[VectorHit] = vector_index.search(query, embedder, candidate_limit)
    fused = reciprocal_rank_fusion([lexical_hits, dense_hits])[:candidate_limit]
    if not fused:
        return []
    rerank_scores = {
        (chunk.document_id, chunk.chunk_index): score
        for chunk, score in lexical_rerank(query, [row[0] for row in fused])
    }
    ordered = sorted(
        fused,
        key=lambda row: (
            -rerank_scores.get((row[0].document_id, row[0].chunk_index), 0.0),
            -row[1],
            row[0].document_id,
            row[0].chunk_index,
        ),
    )
    return [
        HybridHit(
            chunk,
            score,
            rerank_scores.get((chunk.document_id, chunk.chunk_index), 0.0),
        )
        for chunk, score in ordered[:limit]
    ]
