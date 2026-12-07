# LLM Engineering Lab

A hands-on engineering portfolio for building reliable LLM applications: prompt design, structured outputs, retrieval-augmented generation (RAG), evaluation, and tool-using agents.

## Roadmap

- [x] Establish project scope and engineering principles
- [ ] Prompt engineering patterns with runnable examples
- [ ] Deterministic evaluation harness and regression tests
- [ ] Retrieval pipeline with chunking, ranking, and citations
- [ ] Tool-calling agent with bounded execution
- [ ] API integration, observability, and deployment

## Principles

- Prefer measurable behavior over prompt cleverness.
- Keep model/provider integrations behind interfaces.
- Treat retrieved documents and tool outputs as untrusted input.
- Make failures, latency, and token/cost usage observable.
- Never commit API keys or private data.

## Repository layout

```
src/llm_lab/       reusable application code
tests/             automated tests
examples/          runnable examples
docs/              design notes and experiments
```

## Getting started

Python 3.11+ is recommended. Install development dependencies with `python -m pip install -e ".[dev]"` once the package scaffold is added.

## License

MIT
