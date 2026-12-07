import json
from io import BytesIO

from llm_lab.ollama_provider import OllamaProvider


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def read(self):
        return json.dumps(self.payload).encode()


def test_ollama_embeddings_and_generation(monkeypatch):
    responses = [
        {"embeddings": [[0.1, 0.2], [0.3, 0.4]]},
        {
            "model": "local-model",
            "message": {"content": "Answer"},
            "prompt_eval_count": 12,
            "eval_count": 5,
        },
    ]

    def fake_urlopen(request, timeout):
        return FakeResponse(responses.pop(0))

    monkeypatch.setattr("llm_lab.ollama_provider.urlopen", fake_urlopen)
    provider = OllamaProvider(model="local-model")
    assert provider.embed(["one", "two"]) == [[0.1, 0.2], [0.3, 0.4]]
    result = provider.generate("system", "question")
    assert result.text == "Answer"
    assert result.input_tokens == 12
    assert result.output_tokens == 5
