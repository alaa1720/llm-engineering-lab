"""Offline retrieval metrics for small, labeled evaluation datasets."""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

from .retrieval import Chunk


class RetrievalHit(Protocol):
    chunk: Chunk


@dataclass(frozen=True, slots=True)
class RetrievalCase:
    query_id: str
    query: str
    relevant_document_ids: frozenset[str]


@dataclass(frozen=True, slots=True)
class RetrievalCaseResult:
    query_id: str
    recall_at_k: float
    reciprocal_rank: float


@dataclass(frozen=True, slots=True)
class RetrievalEvaluation:
    k: int
    recall_at_k: float
    mean_reciprocal_rank: float
    cases: tuple[RetrievalCaseResult, ...]


def evaluate_retrieval(
    cases: Iterable[RetrievalCase],
    retrieve: Callable[[str, int], Sequence[RetrievalHit]],
    k: int = 5,
) -> RetrievalEvaluation:
    """Calculate macro Recall@k and MRR using document IDs as relevance labels."""
    if k <= 0:
        raise ValueError("k must be positive")
    case_results = []
    for case in cases:
        if not case.relevant_document_ids:
            raise ValueError(f"Case {case.query_id} must have at least one relevant document")
        hits = retrieve(case.query, k)[:k]
        ranked_ids = [hit.chunk.document_id for hit in hits]
        relevant_found = set(ranked_ids) & case.relevant_document_ids
        recall = len(relevant_found) / len(case.relevant_document_ids)
        reciprocal_rank = next(
            (1.0 / rank for rank, doc_id in enumerate(ranked_ids, start=1)
             if doc_id in case.relevant_document_ids),
            0.0,
        )
        case_results.append(
            RetrievalCaseResult(case.query_id, recall, reciprocal_rank)
        )
    if not case_results:
        raise ValueError("At least one retrieval evaluation case is required")
    count = len(case_results)
    return RetrievalEvaluation(
        k=k,
        recall_at_k=sum(result.recall_at_k for result in case_results) / count,
        mean_reciprocal_rank=sum(result.reciprocal_rank for result in case_results) / count,
        cases=tuple(case_results),
    )
