import pytest

from llm_lab.retrieval import Document, chunk_documents, search


def test_chunking_preserves_source_and_overlap():
    chunks = chunk_documents(
        [Document("guide", "one two three four five six", "guide.md")],
        chunk_size=4,
        overlap=2,
    )
    assert [chunk.text for chunk in chunks] == ["one two three four", "three four five six"]
    assert all(chunk.source == "guide.md" for chunk in chunks)


def test_search_returns_ranked_source_aware_hits():
    chunks = chunk_documents(
        [
            Document("a", "PostgreSQL stores relational data", "db.md"),
            Document("b", "RabbitMQ routes asynchronous messages", "queue.md"),
        ]
    )
    hits = search(chunks, "RabbitMQ messages")
    assert hits[0].chunk.document_id == "b"
    assert hits[0].chunk.source == "queue.md"


def test_invalid_chunk_configuration_is_rejected():
    with pytest.raises(ValueError):
        chunk_documents([], chunk_size=2, overlap=2)
