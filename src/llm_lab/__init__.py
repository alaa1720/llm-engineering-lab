"""Reusable building blocks for reliable LLM applications."""

from .evaluation import EvalCase, EvalResult, evaluate_exact_match
from .prompts import PromptTemplate
from .providers import GenerationResult, OpenAIProvider
from .retrieval import Chunk, Document, SearchHit, chunk_documents, search
from .retrieval_evaluation import RetrievalCase, RetrievalEvaluation, evaluate_retrieval
from .vector_search import InMemoryVectorIndex, VectorHit

__all__ = [
    "Chunk",
    "Document",
    "EvalCase",
    "EvalResult",
    "GenerationResult",
    "InMemoryVectorIndex",
    "OpenAIProvider",
    "PromptTemplate",
    "RetrievalCase",
    "RetrievalEvaluation",
    "SearchHit",
    "VectorHit",
    "chunk_documents",
    "evaluate_exact_match",
    "evaluate_retrieval",
    "search",
]
