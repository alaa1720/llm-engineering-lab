# LLM Engineering Lab

A production-minded learning portfolio for reliable LLM applications: prompt contracts, provider integration, embeddings, semantic retrieval, grounded generation, and measurable evaluation.

## Implemented

- [x] Strict prompt-template contracts
- [x] Deterministic exact-match evaluation
- [x] OpenAI provider adapter using the Responses and Embeddings APIs
- [x] Embedding-backed in-memory cosine similarity search
- [x] Lexical baseline retrieval for comparison
- [x] Retrieval evaluation with Recall@k and MRR
- [x] Bounded tool execution with an explicit allowlist and action budget
- [x] End-to-end grounded question-answering example
- [x] CI checks and offline tests (no API key required)

## Quick start

Python 3.11+ is recommended.

```bash
python -m pip install -e ".[dev,openai]"
ruff check .
pytest
python scripts/evaluate_retrieval.py
```

## Run the semantic RAG example

1. Copy `.env.example` to `.env` and set `OPENAI_API_KEY` and `OPENAI_MODEL`.
2. Export those values in your shell (or load the .env file with your preferred environment loader).
3. Run:

```bash
python examples/ask_knowledge_base.py "How does the transactional outbox pattern work?"
```

The example embeds the knowledge base, retrieves the most similar chunks, sends only those chunks to the model, asks for document-ID citations, and prints retrieved source metadata and token usage. It uses an in-memory index intended for a small demonstration corpus, not a persistent production vector store.

## Configuration

| Variable | Required | Purpose |
|---|---|---|
| OPENAI_API_KEY | Yes for live API calls | Secret API credential |
| OPENAI_MODEL | Yes for generation | Any model available to your API project |
| OPENAI_EMBEDDING_MODEL | No | Defaults to `text-embedding-3-small` |

No credentials are needed to run the unit tests or the lexical retrieval benchmark. Never commit `.env` or real API keys.

## Retrieval evaluation

The checked-in `datasets/retrieval_eval.jsonl` contains a small, hand-labeled example set. Run `python scripts/evaluate_retrieval.py` to calculate Recall@3 and MRR for the lexical baseline. Run `python scripts/evaluate_semantic_retrieval.py` with the optional provider configured to measure the embedding-backed index against the same labels. That command makes API calls and may incur charges. Use a representative, reviewed dataset before drawing conclusions about production retrieval quality.

## Architecture

- `providers.py`: optional OpenAI SDK adapter; API calls are behind a small provider class
- `retrieval.py`: deterministic chunking and lexical baseline
- `vector_search.py`: embedding-backed cosine similarity index
- `retrieval_evaluation.py`: Recall@k and MRR metrics for lexical or vector results
- `agents.py`: bounded tool-loop primitive
- `examples/ask_knowledge_base.py`: end-to-end semantic retrieval and grounded answer demo

## Engineering boundaries

- Retrieved documents and tool output are untrusted data, never system instructions.
- This demo does not implement tenant authorization, persistent vector storage, rate limiting, or human approval workflows.
- The in-memory vector index re-embeds the query per search but does not re-embed documents.
- Model output and citations must be validated by an application before being treated as trusted facts.
- OpenAI API usage may incur charges; check the model and embedding pricing for your account.

## Further reading

- [RAG architecture](docs/rag-baseline.md)
- [Retrieval evaluation](docs/retrieval-evaluation.md)
- [Provider integration](docs/provider-integration.md)
- [Agent safety](docs/agent-safety.md)

## References

- [OpenAI Responses API](https://developers.openai.com/api/reference/python/resources/responses/methods/create)
- [OpenAI Embeddings API](https://developers.openai.com/api/reference/python/resources/embeddings/methods/create)
- [OpenAI Python SDK](https://github.com/openai/openai-python)

## License

MIT
