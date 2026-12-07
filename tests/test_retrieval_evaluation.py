import pytest

from llm_lab.retrieval import Chunk, SearchHit
from llm_lab.retrieval_evaluation import RetrievalCase, evaluate_retrieval


def test_recall_at_k_and_mrr_are_calculated():
    ranked = [
        SearchHit(Chunk("wrong", 0, "x", "x.md"), 0.9),
        SearchHit(Chunk("right", 0, "y", "y.md"), 0.8),
    ]
    result = evaluate_retrieval(
        [RetrievalCase("q1", "query", frozenset({"right"}))],
        lambda _query, _k: ranked,
        k=2,
    )
    assert result.recall_at_k == 1.0
    assert result.mean_reciprocal_rank == 0.5


def test_evaluation_requires_positive_k():
    with pytest.raises(ValueError, match="k must"):
        evaluate_retrieval([], lambda _query, _k: [], k=0)


def test_evaluation_rejects_empty_labels():
    with pytest.raises(ValueError, match="relevant"):
        evaluate_retrieval(
            [RetrievalCase("q1", "query", frozenset())],
            lambda _query, _k: [],
        )
