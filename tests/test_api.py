from types import SimpleNamespace

from fastapi.testclient import TestClient

from llm_lab.api import create_app
from llm_lab.retrieval import Chunk


class FakeProvider:
    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def generate(self, system_prompt, user_prompt):
        assert "untrusted data" in system_prompt
        return SimpleNamespace(
            text="The outbox stores events in the same transaction. [outbox]",
            model="fake",
            input_tokens=10,
            output_tokens=8,
        )


class FakeStore:
    def __init__(self):
        self.chunks = []

    def upsert(self, chunks, vectors):
        self.chunks.extend(chunks)
        return len(chunks)

    def all_chunks(self):
        return self.chunks

    def search(self, vector, limit=20):
        return [(chunk, 0.9) for chunk in self.chunks[:limit]]


def test_api_health_ingest_and_ask():
    client = TestClient(create_app(FakeStore(), FakeProvider()))
    assert client.get("/health").json() == {"status": "ok"}
    ingest = client.post(
        "/documents",
        json={
            "documents": [
                {
                    "document_id": "outbox",
                    "text": "The transactional outbox stores business data and an event in one transaction.",
                    "source": "outbox.md",
                }
            ]
        },
    )
    assert ingest.status_code == 201
    answer = client.post("/ask", json={"question": "How does outbox work?"})
    assert answer.status_code == 200
    assert answer.json()["sources"][0]["document_id"] == "outbox"


def test_api_rejects_ask_when_knowledge_base_empty():
    client = TestClient(create_app(FakeStore(), FakeProvider()))
    response = client.post("/ask", json={"question": "question"})
    assert response.status_code == 409
