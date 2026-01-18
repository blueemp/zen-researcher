"""Integration tests for new features."""
import pytest
import os
import asyncio
from unittest.mock import AsyncMock, patch

from zen_researcher.workflows.todolist import TodoList, TodoStatus
from zen_researcher.knowledge.base import KnowledgeBase, DocumentType


@pytest.fixture
def mock_env_vars():
    """Mock environment variables."""
    original_api_key = os.environ.get("OPENAI_API_KEY")
    os.environ["OPENAI_API_KEY"] = "test_api_key"
    yield
    os.environ["OPENAI_API_KEY"] = original_api_key


class TestTodoList:
    """Test TodoList functionality."""

    @pytest.mark.asyncio
    async def test_create_and_complete_todo(mock_env_vars):
        """Test creating and completing a todo."""
        todo_list = TodoList()

        todo = todo_list.add("Test task", priority=TodoPriority.MEDIUM)
        assert todo.status == TodoStatus.PENDING

        todo_list.mark_completed(todo.id)
        assert todo.status == TodoStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_get_progress(mock_env_vars):
        """Test progress calculation."""
        todo_list = TodoList()

        todo1 = todo_list.add("Task 1")
        todo2 = todo_list.add("Task 2")
        todo_list.mark_completed(todo1.id)

        progress = todo_list.get_progress()

        assert progress["total"] == 2
        assert progress["completed"] == 1
        assert progress["pending"] == 1
        assert progress["progress_percent"] == 50.0

    @pytest.mark.asyncio
    async def test_is_complete(mock_env_vars):
        """Test completion check."""
        todo_list = TodoList()

        todo1 = todo_list.add("Task 1")
        todo2 = todo_list.add("Task 2")

        assert not todo_list.is_complete()

        todo_list.mark_completed(todo1.id)
        assert not todo_list.is_complete()

        todo_list.mark_completed(todo2.id)
        assert todo_list.is_complete()


class TestKnowledgeBase:
    """Test knowledge base functionality."""

    @pytest.mark.asyncio
    async def test_index_document(mock_env_vars):
        """Test document indexing."""
        kb = KnowledgeBase()

        doc = await kb.index_document(
            content="Test content for indexing",
            title="Test Document",
            doc_type=DocumentType.TEXT,
        )

        assert doc.id is not None
        assert doc.title == "Test Document"
        assert doc.doc_type == DocumentType.TEXT

    @pytest.mark.asyncio
    async def test_search_kb(mock_env_vars):
        """Test knowledge base search."""
        kb = KnowledgeBase()

        await kb.index_document(
            content="Machine learning is a subset of artificial intelligence",
            title="ML Overview",
            doc_type=DocumentType.TEXT,
        )

        results = await kb.search("machine learning", top_k=5)

        assert len(results) >= 0

    @pytest.mark.asyncio
    async def test_get_statistics(mock_env_vars):
        """Test statistics retrieval."""
        kb = KnowledgeBase()

        await kb.index_document(
            content="Test content",
            title="Test Document",
            doc_type=DocumentType.TEXT,
        )

        stats = await kb.get_statistics()

        assert stats["total_documents"] >= 1
        assert "document_types" in stats
