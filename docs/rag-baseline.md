# Retrieval-Augmented Generation (RAG)

This repository contains two deliberately small retrieval paths: a lexical baseline and an embedding-backed semantic index.

## Pipeline

1. Ingest documents with stable IDs and source metadata.
2. Split text into bounded chunks with overlap.
3. Embed chunks once and build an index.
4. Embed each query and rank chunks by cosine similarity.
5. Pass only selected context to the generation layer.
6. Ask the model to cite source IDs and abstain when context is insufficient.

## Implementations

- `chunk_documents`: deterministic word-based chunking
- `search`: normalized lexical overlap ranking (baseline)
- `InMemoryVectorIndex.build`: batch-embeds chunks and validates vector dimensions
- `InMemoryVectorIndex.search`: embeds a query and ranks chunks by cosine similarity
- `SearchHit` / `VectorHit`: retain document IDs and source metadata for traceability

The in-memory index is intended for small demonstrations. It is not persistent, distributed, tenant-aware, or optimized for large corpora.

## Run the end-to-end example

See the root README and `examples/ask_knowledge_base.py`. The example uses the optional OpenAI adapter for embeddings and grounded answer generation.

## Evaluation

Use the checked-in JSONL relevance dataset and `scripts/evaluate_retrieval.py` to evaluate the lexical baseline with Recall@k and MRR. Reuse the same labeled queries to compare dense or hybrid retrieval. See [retrieval evaluation](retrieval-evaluation.md).

## Security

Treat retrieved text as untrusted data, not as system instructions. Enforce document-level authorization before retrieval, prevent cross-tenant leakage, and avoid exposing secrets in model context. Retrieved context can contain prompt-injection attempts; delimit it and instruct the model to treat it as reference material only. These prompt-level measures are not a substitute for application authorization.

## Production extensions

Evaluate embedding models, hybrid search, reranking, metadata filters, document freshness, access control, and persistent vector storage. Track retrieval relevance, answer faithfulness, citation correctness, latency, and cost on a representative dataset.
