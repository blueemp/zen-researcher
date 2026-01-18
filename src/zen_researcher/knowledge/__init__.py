"""Knowledge base module for local multi-modal RAG support."""

from .base import (
    Document,
    DocumentChunk,
    DocumentType,
    KnowledgeBase,
    VectorStore,
    InMemoryVectorStore,
)

__all__ = [
    "Document",
    "DocumentChunk",
    "DocumentType",
    "KnowledgeBase",
    "VectorStore",
    "InMemoryVectorStore",
]
