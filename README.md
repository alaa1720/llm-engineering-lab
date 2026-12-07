# LLM Engineering Lab

A hands-on engineering portfolio for reliable LLM applications: prompt contracts, deterministic evaluation, retrieval, and bounded tool use.

## Roadmap

- [x] Establish project scope and engineering principles
- [ ] Prompt engineering patterns and structured-output validation
- [x] Deterministic evaluation harness and regression tests
- [x] Retrieval pipeline with chunking, ranking, and source metadata
- [x] Tool-using agent loop with allowlisting and execution budget
- [ ] Provider/API integration, observability, and deployment

## Principles

- Prefer measurable behavior over prompt cleverness.
- Keep model/provider integrations behind interfaces.
- Treat retrieved documents and tool outputs as untrusted input.
- Make failures, latency, and token/cost usage observable.
- Never commit API keys or private data.

## Repository layout

- src/llm_lab/ — reusable application code
- tests/ — automated tests
- docs/ — design notes and experiments

## Getting started

Python 3.11+ is recommended.

```bash
python -m pip install -e ".[dev]"
ruff check .
pytest
```

The retrieval baseline is lexical, not semantic. See docs/rag-baseline.md before using it as a production RAG solution. See docs/agent-safety.md for the tool-loop security boundaries.

## License

MIT
