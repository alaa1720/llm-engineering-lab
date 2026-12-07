# Persistent Hybrid RAG API

This milestone adds an HTTP interface, local persistence, and a hybrid retrieval pipeline.

## Architecture

1. FastAPI validates document-ingestion and question requests.
2. Documents are split into stable chunks and embedded by the configured provider.
3. Qdrant stores vectors and chunk metadata on disk.
4. Retrieval combines dense Qdrant results and lexical results using reciprocal-rank fusion (RRF).
5. A deterministic lexical reranking stage reorders the fused candidate shortlist.
6. The generator receives only retrieved context and is instructed to treat it as untrusted data.

The included lexical reranker is a transparent baseline, not a neural cross-encoder. Replace it with a measured cross-encoder only after evaluating quality and latency on a representative dataset.

## Free local setup

Install Ollama and pull local models:

```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

Then install and start the API:

```bash
python -m pip install -e ".[rag,dev]"
python examples/serve_rag_api.py
```

The API binds to 127.0.0.1 by default. Qdrant data is stored under .qdrant and should not be committed.

## API examples

Ingest:

```bash
curl -X POST http://127.0.0.1:8000/documents \
  -H "Content-Type: application/json" \
  -d '{"documents":[{"document_id":"outbox","text":"The transactional outbox stores business data and an event in one database transaction.","source":"docs/outbox.md"}]}'
```

Ask:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"How does the transactional outbox work?","top_k":5}'
```

Interactive API docs: http://127.0.0.1:8000/docs

## Operational boundaries

- Embedded Qdrant mode is for one local process. Use a Qdrant server for concurrent workers or replicas.
- The sample API has no authentication, tenant isolation, rate limiting, or upload-size policy beyond request validation. Do not expose it publicly as-is.
- Local model quality and speed depend on hardware and model choice.
- The lexical reranker is a baseline; benchmark a cross-encoder before claiming neural reranking.
- API tests use injected fakes and do not download models or require a running Qdrant/Ollama service.
