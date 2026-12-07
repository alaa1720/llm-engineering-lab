"""A transparent, dependency-free baseline retrieval pipeline."""

from dataclasses import dataclass
import re


@dataclass(frozen=True, slots=True)
class Document:
    document_id: str
    text: str
    source: str


@dataclass(frozen=True, slots=True)
class Chunk:
    document_id: str
    chunk_index: int
    text: str
    source: str


@dataclass(frozen=True, slots=True)
class SearchHit:
    chunk: Chunk
    score: float


def chunk_documents(
    documents: list[Document], chunk_size: int = 120, overlap: int = 20
) -> list[Chunk]:
    """Split documents into word-based chunks with stable source metadata."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0")
    chunks: list[Chunk] = []
    step = chunk_size - overlap
    for document in documents:
        words = document.text.split()
        for index, start in enumerate(range(0, len(words), step)):
            text = " ".join(words[start : start + chunk_size])
            if text:
                chunks.append(Chunk(document.document_id, index, text, document.source))
            if start + chunk_size >= len(words):
                break
    return chunks


def search(chunks: list[Chunk], query: str, limit: int = 5) -> list[SearchHit]:
    """Rank chunks by normalized lexical overlap; this is a baseline, not semantic search."""
    if limit <= 0:
        raise ValueError("limit must be positive")
    terms = set(re.findall(r"[a-z0-9]+", query.casefold()))
    if not terms:
        return []
    hits: list[SearchHit] = []
    for chunk in chunks:
        words = re.findall(r"[a-z0-9]+", chunk.text.casefold())
        vocabulary = set(words)
        score = len(terms & vocabulary) / len(terms)
        if score:
            hits.append(SearchHit(chunk, score))
    return sorted(hits, key=lambda hit: (-hit.score, hit.chunk.document_id, hit.chunk.chunk_index))[
        :limit
    ]
