from llm_lab.qdrant_store import QdrantChunkStore
from llm_lab.retrieval import Chunk


def test_qdrant_store_persists_chunks_and_searches(tmp_path):
    path = str(tmp_path / "qdrant")
    store = QdrantChunkStore(path=path, collection="test_knowledge")
    chunk = Chunk("doc-1", 0, "transactional outbox pattern", "outbox.md")
    assert store.upsert([chunk], [[1.0, 0.0, 0.0]]) == 1
    assert store.all_chunks() == [chunk]
    hits = store.search([1.0, 0.0, 0.0], limit=1)
    assert hits[0][0] == chunk
    store.client.close()

    reopened = QdrantChunkStore(path=path, collection="test_knowledge")
    assert reopened.all_chunks() == [chunk]
    reopened.client.close()
