# LLM Engineering Lab

A practical portfolio for reliable LLM applications: provider integration, embeddings, persistent vector search, hybrid retrieval, grounded generation, evaluation, and API engineering.

## Implemented

- [x] Strict prompt-template contracts and deterministic evaluation
- [x] OpenAI provider adapter (Responses and Embeddings APIs)
- [x] Local Ollama provider (no hosted API key required)
- [x] In-memory semantic search and lexical retrieval baseline
- [x] Persistent local Qdrant vector storage
- [x] Hybrid dense + lexical retrieval with reciprocal-rank fusion
- [x] Explicit lexical reranking baseline
- [x] FastAPI ingestion and question-answering endpoints
- [x] Grounded answers with source metadata and token usage
- [x] Retrieval evaluation (Recall@k and MRR), offline tests, and CI

## Quick start: local and free

Requirements: Python 3.11+, [Ollama](https://ollama.com/), and enough RAM for the models you choose.

Pull local models:

```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

Install and start the API:

```bash
python -m pip install -e ".[rag,dev]"
python examples/serve_rag_api.py
```

The API listens on 127.0.0.1:8000. Open http://127.0.0.1:8000/docs for interactive API documentation. Qdrant persists its data in .qdrant/.

## Use the API

Ingest a document:

```bash
curl -X POST http://127.0.0.1:8000/documents \
  -H "Content-Type: application/json" \
  -d '{"documents":[{"document_id":"outbox","text":"The transactional outbox stores business data and an event in one database transaction.","source":"docs/outbox.md"}]}'
```

Ask a question:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"How does the transactional outbox work?","top_k":5}'
```

## Run checks

```bash
python -m pip install -e ".[dev,rag]"
ruff check .
pytest
python scripts/evaluate_retrieval.py
```

Tests use fake providers for API behavior and a temporary local Qdrant collection for persistence. They do not call a hosted LLM API or download model weights.

## Optional hosted OpenAI provider

The original command-line RAG example still supports OpenAI. Install `python -m pip install -e ".[openai,dev]"`, set `OPENAI_API_KEY` and `OPENAI_MODEL`, then run:

```bash
python examples/ask_knowledge_base.py "How does the transactional outbox pattern work?"
```

Hosted API usage may incur charges. The new FastAPI example defaults to local Ollama instead.

## Architecture

- `providers.py`: OpenAI Responses and Embeddings adapter
- `ollama_provider.py`: local Ollama chat and embedding adapter
- `retrieval.py`: deterministic chunking and lexical baseline
- `vector_search.py`: in-memory cosine similarity index
- `qdrant_store.py`: persistent Qdrant storage
- `hybrid_retrieval.py`: reciprocal-rank fusion and lexical reranking
- `api.py`: dependency-injected FastAPI application factory
- `agents.py`: bounded tool-execution loop
- `retrieval_evaluation.py`: Recall@k and MRR metrics

## Engineering boundaries

- Retrieved documents and tool output are untrusted data, never system instructions.
- The included reranker is a lexical baseline, not a neural cross-encoder. A cross-encoder should be added only after measuring quality and latency on a representative evaluation set.
- Embedded Qdrant mode is intended for one local process; use a Qdrant server for concurrent workers or replicas.
- The sample API intentionally binds to localhost. It has no authentication, tenant isolation, rate limiting, or production upload controls and must not be exposed publicly as-is.
- The current API loads up to 10,000 stored chunks into memory for its lexical candidate search; this is a learning implementation, not a large-corpus architecture.
- The checked-in retrieval evaluation set is small and illustrative. Its scores are not production-quality evidence.
- Never commit .env, API keys, or the local .qdrant data directory.

## Further reading

- [Persistent hybrid RAG API](docs/persistent-hybrid-rag-api.md)
- [RAG architecture](docs/rag-baseline.md)
- [Retrieval evaluation](docs/retrieval-evaluation.md)
- [Provider integration](docs/provider-integration.md)
- [Agent safety](docs/agent-safety.md)

## References

- [Ollama API](https://github.com/ollama/ollama/blob/main/docs/api.md)
- [Qdrant local mode](https://qdrant.tech/documentation/guides/installation/#local-deployment)
- [FastAPI documentation](https://fastapi.tiangolo.com/)
- [OpenAI Responses API](https://developers.openai.com/api/reference/python/resources/responses/methods/create)

## License

MIT
