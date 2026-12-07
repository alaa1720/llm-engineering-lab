"""Evaluate lexical retrieval against the checked-in JSONL relevance dataset."""

from __future__ import annotations

import json
from pathlib import Path

from llm_lab.retrieval import Document, chunk_documents, search
from llm_lab.retrieval_evaluation import RetrievalCase, evaluate_retrieval


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    documents = [
        Document(
            "outbox",
            "Transactional outbox writes business data and event records in one database "
            "transaction, then a dispatcher publishes pending messages.",
            "distributed-systems/outbox.md",
        ),
        Document(
            "circuit-breaker",
            "Circuit breakers stop repeated calls to unhealthy dependencies. States are "
            "closed, open, and half-open.",
            "distributed-systems/reliability.md",
        ),
        Document(
            "idempotency",
            "Idempotency prevents duplicate business effects when a message or request "
            "is delivered more than once.",
            "distributed-systems/idempotency.md",
        ),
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
    chunks = chunk_documents(documents, chunk_size=100, overlap=10)
    result = evaluate_retrieval(
        cases,
        lambda query, k: search(chunks, query, limit=k),
        k=3,
    )
    print(f"Recall@{result.k}: {result.recall_at_k:.3f}")
    print(f"MRR: {result.mean_reciprocal_rank:.3f}")
    for case in result.cases:
        print(
            f"{case.query_id}: Recall@{result.k}={case.recall_at_k:.3f}, "
            f"RR={case.reciprocal_rank:.3f}"
        )


if __name__ == "__main__":
    main()
