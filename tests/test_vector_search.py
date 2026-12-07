import pytest

from llm_lab.retrieval import Chunk
from llm_lab.vector_search import InMemoryVectorIndex


class FakeEmbedder:
    def __init__(self, vectors):
        self.vectors = vectors

    def embed(self, texts):
        return self.vectors[: len(texts)]


def chunks():
    return [
        Chunk("a", 0, "database transaction", "db.md"),
        Chunk("b", 0, "message queue", "queue.md"),
    ]


def test_vector_index_ranks_by_cosine_similarity():
    embedder = FakeEmbedder([[1.0, 0.0], [0.0, 1.0]])
    index = InMemoryVectorIndex.build(chunks(), embedder)
    hits = index.search("database", FakeEmbedder([[0.9, 0.1]]), limit=2)
    assert hits[0].chunk.document_id == "a"
    assert hits[0].score > hits[1].score


def test_vector_index_rejects_dimension_mismatch():
    with pytest.raises(ValueError, match="dimensions"):
        InMemoryVectorIndex.build(chunks(), FakeEmbedder([[1.0, 0.0], [1.0]]))


def test_vector_index_rejects_zero_vectors():
    with pytest.raises(ValueError, match="zero"):
        InMemoryVectorIndex.build(chunks(), FakeEmbedder([[0.0, 0.0], [0.0, 1.0]]))


def test_vector_index_rejects_invalid_limit():
    index = InMemoryVectorIndex.build(chunks(), FakeEmbedder([[1.0, 0.0], [0.0, 1.0]]))
    with pytest.raises(ValueError, match="limit"):
        index.search("query", FakeEmbedder([[1.0, 0.0]]), limit=0)
