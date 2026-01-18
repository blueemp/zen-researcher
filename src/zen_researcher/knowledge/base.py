"""Local multi-modal knowledge base with RAG support."""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from datetime import datetime
from pathlib import Path
import asyncio
from enum import Enum


class DocumentType(Enum):
    """Supported document types."""

    TEXT = "text"
    PDF = "pdf"
    MARKDOWN = "markdown"
    HTML = "html"
    CODE = "code"


@dataclass
class Document:
    """A document in the knowledge base."""

    id: str
    content: str
    title: str
    doc_type: DocumentType
    source: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.utcnow)
    chunks: List["DocumentChunk"] = field(default_factory=list)


@dataclass
class DocumentChunk:
    """A chunk of a document for embedding."""

    id: str
    document_id: str
    content: str
    embedding: Optional[List[float]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class VectorStore:
    """Abstract base class for vector storage."""

    def __init__(self):
        self.documents: List[Document] = []

    async def add_document(self, document: Document) -> str:
        """Add a document to the store."""
        raise NotImplementedError

    async def search(
        self,
        query: str,
        top_k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[DocumentChunk]:
        """Search for similar documents."""
        raise NotImplementedError

    async def get_document(self, document_id: str) -> Optional[Document]:
        """Get document by ID."""
        for doc in self.documents:
            if doc.id == document_id:
                return doc
        return None

    async def delete_document(self, document_id: str) -> bool:
        """Delete document by ID."""
        doc = await self.get_document(document_id)
        if doc:
            self.documents.remove(doc)
            return True
        return False


class InMemoryVectorStore(VectorStore):
    """In-memory vector store for development/testing."""

    def __init__(self):
        super().__init__()
        self.embeddings: Dict[str, List[float]] = {}

    async def add_document(self, document: Document) -> str:
        """Add a document to the store."""
        self.documents.append(document)

        chunk_size = 500
        chunks = []
        for i in range(0, len(document.content), chunk_size):
            chunk_id = f"{document.id}_chunk_{len(chunks)}"
            chunk_content = document.content[i : i + chunk_size]
            chunk = DocumentChunk(
                id=chunk_id,
                document_id=document.id,
                content=chunk_content,
                metadata={
                    **document.metadata,
                    "chunk_index": len(chunks),
                    "document_title": document.title,
                },
            )
            chunks.append(chunk)
            document.chunks.append(chunk)

        return document.id

    async def search(
        self,
        query: str,
        top_k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[DocumentChunk]:
        """Simple similarity search based on text overlap."""
        query_lower = query.lower()

        scores = []
        for doc in self.documents:
            for chunk in doc.chunks:
                if filter_metadata:
                    for key, value in filter_metadata.items():
                        if chunk.metadata.get(key) != value:
                            break
                    else:
                        continue

                chunk_lower = chunk.content.lower()
                overlap = len(set(query_lower.split()) & set(chunk_lower.split()))
                total_words = len(query_lower.split())

                score = overlap / total_words if total_words > 0 else 0
                scores.append((score, chunk))

        scores.sort(key=lambda x: x[0], reverse=True)
        return [chunk for _, chunk in scores[:top_k]]


class KnowledgeBase:
    """Main knowledge base manager."""

    def __init__(self, vector_store: Optional[VectorStore] = None):
        self.vector_store = vector_store or InMemoryVectorStore()

    async def index_document(
        self,
        content: str,
        title: str,
        doc_type: DocumentType = DocumentType.TEXT,
        source: str = "local",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Document:
        """Index a new document."""
        import uuid

        doc_id = f"doc_{uuid.uuid4().hex[:8]}"

        document = Document(
            id=doc_id,
            content=content,
            title=title,
            doc_type=doc_type,
            source=source,
            metadata=metadata or {},
        )

        await self.vector_store.add_document(document)
        return document

    async def search(
        self,
        query: str,
        top_k: int = 5,
        filter_by_type: Optional[DocumentType] = None,
    ) -> List[DocumentChunk]:
        """Search knowledge base for relevant content."""
        chunks = await self.vector_store.search(query, top_k=top_k)

        if filter_by_type:
            filtered = []
            for chunk in chunks:
                doc = await self.vector_store.get_document(chunk.document_id)
                if doc and doc.doc_type == filter_by_type:
                    filtered.append(chunk)
            chunks = filtered

        return chunks

    async def get_document(self, document_id: str) -> Optional[Document]:
        """Get document by ID."""
        return await self.vector_store.get_document(document_id)

    async def delete_document(self, document_id: str) -> bool:
        """Delete document by ID."""
        return await self.vector_store.delete_document(document_id)

    async def list_documents(self) -> List[Document]:
        """List all documents in the knowledge base."""
        return self.vector_store.documents

    async def get_statistics(self) -> Dict[str, Any]:
        """Get knowledge base statistics."""
        documents = await self.list_documents()

        type_counts = {}
        for doc in documents:
            type_counts[doc.doc_type.value] = type_counts.get(doc.doc_type.value, 0) + 1

        total_chunks = sum(len(doc.chunks) for doc in documents)

        return {
            "total_documents": len(documents),
            "total_chunks": total_chunks,
            "document_types": type_counts,
            "last_updated": datetime.utcnow().isoformat(),
        }
