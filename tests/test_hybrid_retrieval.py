from llm_lab.hybrid_retrieval import hybrid_search, reciprocal_rank_fusion
from llm_lab.retrieval import Chunk, SearchHit
from llm_lab.vector_search import InMemoryVectorIndex, VectorHit


class FakeEmbedder:
    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


def test_reciprocal_rank_fusion_rewards_consensus():
    a = Chunk("a", 0, "database transaction", "a.md")
    b = Chunk("b", 0, "message queue", "b.md")
    fused = reciprocal_rank_fusion(
        [[SearchHit(a, 0.9), SearchHit(b, 0.5)], [VectorHit(b, 0.99), VectorHit(a, 0.1)]]
    )
    assert {chunk.document_id for chunk, _ in fused} == {"a", "b"}
    assert fused[0][1] == fused[1][1]


def test_hybrid_search_returns_ranked_hits():
    chunks = [
        Chunk("a", 0, "database transaction and outbox", "a.md"),
        Chunk("b", 0, "message broker delivery", "b.md"),
    ]
    embedder = FakeEmbedder()
    index = InMemoryVectorIndex.build(chunks, embedder)
    hits = hybrid_search(chunks, "database transaction", index, embedder, limit=2)
    assert hits[0].chunk.document_id == "a"
    assert hits[0].rerank_score > hits[1].rerank_score
