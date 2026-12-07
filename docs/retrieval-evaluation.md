# Retrieval Evaluation

A retrieval system should be evaluated against labeled queries rather than a few hand-picked demonstrations.

## Dataset format

The JSONL dataset uses one record per query:

```json
{
  "query_id": "q1",
  "query": "How do we publish database events reliably?",
  "relevant_document_ids": ["outbox"]
}
```

Each relevance label identifies a document expected to appear in the retrieved results. Add multiple relevant IDs when more than one document is useful.

## Metrics

- Recall@k: fraction of all labeled relevant documents retrieved in the first k results, averaged across queries.
- Mean Reciprocal Rank (MRR): average reciprocal rank of the first relevant result; a first-position hit contributes 1.0, a second-position hit 0.5.

The implementation reports per-query metrics as well as macro averages.

## Run

```bash
python scripts/evaluate_retrieval.py
```

With `OPENAI_API_KEY` and `OPENAI_MODEL` configured and the optional SDK installed, run the embedding-backed benchmark too:

```bash
python scripts/evaluate_semantic_retrieval.py
```

The semantic benchmark makes embedding API calls and may incur charges. Both scripts use the same relevance labels; the semantic benchmark indexes `datasets/sample_knowledge_base.jsonl`.

This command evaluates the dependency-free lexical baseline. For semantic retrieval, use the same labeled cases with an `InMemoryVectorIndex` and an embedding provider.

## Limitations

The checked-in dataset is deliberately tiny and illustrative. It is not statistically representative and should not be used to claim production retrieval quality. Build a larger query set from real user intents, have domain reviewers validate relevance labels, version the dataset, and compare lexical, dense, and hybrid retrieval under the same conditions.

Track latency and embedding cost alongside relevance metrics. A higher Recall@k is not automatically worth an unacceptable latency or cost increase.
