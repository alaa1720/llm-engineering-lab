# RAG Baseline

The current retrieval module is intentionally dependency-free and lexical. It exists to make chunking, source attribution, ranking, and tests understandable before adding embeddings or a vector database.

## Pipeline

1. Ingest documents with stable IDs and source metadata.
2. Split text into bounded word chunks with overlap.
3. Rank chunks against a query.
4. Pass only selected context to the generation layer.
5. Ask the model to cite source IDs and abstain when context is insufficient.

## Current implementation

- chunk_documents: deterministic word-based chunking
- search: normalized lexical overlap ranking
- SearchHit: returns chunk text and original source metadata

## Limitations

Lexical overlap is not semantic retrieval. It misses paraphrases and does not model document structure, freshness, access control, or relevance feedback. A production system should evaluate embedding models, hybrid search, reranking, metadata filters, and retrieval quality on a representative dataset.

## Security

Treat retrieved text as untrusted data, not as system instructions. Enforce document-level authorization before retrieval, prevent cross-tenant leakage, and avoid exposing secrets in model context.

## Evaluation

Measure Recall@k, MRR or nDCG, citation correctness, answer faithfulness, latency, and cost. Keep a versioned test set so retrieval changes can be compared.
