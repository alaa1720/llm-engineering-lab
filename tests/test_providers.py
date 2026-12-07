from types import SimpleNamespace

import pytest

from llm_lab.providers import OpenAIProvider


class FakeClient:
    def __init__(self):
        self.responses = SimpleNamespace(create=self.create_response)
        self.embeddings = SimpleNamespace(create=self.create_embeddings)
        self.response_args = None
        self.embedding_args = None

    def create_response(self, **kwargs):
        self.response_args = kwargs
        return SimpleNamespace(
            output_text="Grounded answer",
            model="test-model",
            usage=SimpleNamespace(input_tokens=12, output_tokens=7),
        )

    def create_embeddings(self, **kwargs):
        self.embedding_args = kwargs
        return SimpleNamespace(
            data=[
                SimpleNamespace(index=1, embedding=[0.0, 1.0]),
                SimpleNamespace(index=0, embedding=[1.0, 0.0]),
            ]
        )


def test_provider_uses_responses_api_and_returns_usage():
    client = FakeClient()
    provider = OpenAIProvider(model="test-model", client=client)
    result = provider.generate("Be precise", "Explain outbox")
    assert result.text == "Grounded answer"
    assert result.input_tokens == 12
    assert result.output_tokens == 7
    assert client.response_args["store"] is False
    assert client.response_args["instructions"] == "Be precise"


def test_provider_returns_embeddings_in_input_order():
    client = FakeClient()
    provider = OpenAIProvider(model="test-model", client=client)
    vectors = provider.embed(["first", "second"])
    assert vectors == [[1.0, 0.0], [0.0, 1.0]]
    assert client.embedding_args["input"] == ["first", "second"]


def test_provider_does_not_call_api_for_empty_embedding_input():
    client = FakeClient()
    provider = OpenAIProvider(model="test-model", client=client)
    assert provider.embed([]) == []
    assert client.embedding_args is None


def test_provider_requires_model_configuration():
    with pytest.raises(ValueError, match="OPENAI_MODEL"):
        OpenAIProvider(model="", client=FakeClient())
