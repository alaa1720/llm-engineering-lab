"""Evaluate embedding-backed retrieval against the checked-in relevance dataset."""

from __future__ import annotations

import json
from pathlib import Path

from llm_lab.providers import OpenAIProvider
from llm_lab.retrieval import Document, chunk_documents
from llm_lab.retrieval_evaluation import RetrievalCase, evaluate_retrieval
from llm_lab.vector_search import InMemoryVectorIndex


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    documents = [
        Document(**json.loads(line))
        for line in (ROOT / "datasets/sample_knowledge_base.jsonl").read_text().splitlines()
        if line.strip()
    ]
    raw_cases = [
        json.loads(line)
        for line in (ROOT / "datasets/retrieval_eval.jsonl").read_text().splitlines()
        if line.strip()
    ]
    cases = [
        RetrievalCase(row["query_id"], row["query"], frozenset(row["relevant_document_ids"]))
        for row in raw_cases
    ]

    provider = OpenAIProvider()
    chunks = chunk_documents(documents, chunk_size=90, overlap=15)
    index = InMemoryVectorIndex.build(chunks, provider)
    result = evaluate_retrieval(
        cases,
        lambda query, k: index.search(query, provider, limit=k),
        k=3,
    )
    print(f"Semantic Recall@{result.k}: {result.recall_at_k:.3f}")
    print(f"Semantic MRR: {result.mean_reciprocal_rank:.3f}")
    for case in result.cases:
        print(
            f"{case.query_id}: Recall@{result.k}={case.recall_at_k:.3f}, "
            f"RR={case.reciprocal_rank:.3f}"
        )


if __name__ == "__main__":
    main()
