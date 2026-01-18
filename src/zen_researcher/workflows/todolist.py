"""TodoList management for research task tracking."""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from enum import Enum
from datetime import datetime
from pydantic import BaseModel


class TodoStatus(Enum):
    """Todo item status."""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


class TodoPriority(Enum):
    """Todo item priority."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass
class TodoItem:
    """A single todo item in the research process."""

    id: str
    description: str
    status: TodoStatus = TodoStatus.PENDING
    priority: TodoPriority = TodoPriority.MEDIUM
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def mark_completed(self):
        """Mark todo as completed."""
        self.status = TodoStatus.COMPLETED
        self.completed_at = datetime.utcnow()
        self.updated_at = datetime.utcnow()

    def mark_in_progress(self):
        """Mark todo as in progress."""
        self.status = TodoStatus.IN_PROGRESS
        self.updated_at = datetime.utcnow()

    def cancel(self):
        """Cancel todo."""
        self.status = TodoStatus.CANCELLED
        self.updated_at = datetime.utcnow()


class TodoList:
    """Manage todo items for research tasks."""

    def __init__(self):
        self.items: List[TodoItem] = []
        self._counter = 0

    def add(
        self,
        description: str,
        priority: TodoPriority = TodoPriority.MEDIUM,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> TodoItem:
        """Add a new todo item."""
        self._counter += 1
        todo = TodoItem(
            id=f"todo_{self._counter}",
            description=description,
            priority=priority,
            metadata=metadata or {},
        )
        self.items.append(todo)
        return todo

    def get_by_id(self, todo_id: str) -> Optional[TodoItem]:
        """Get todo by ID."""
        for item in self.items:
            if item.id == todo_id:
                return item
        return None

    def get_by_status(self, status: TodoStatus) -> List[TodoItem]:
        """Get todos by status."""
        return [item for item in self.items if item.status == status]

    def get_by_priority(self, priority: TodoPriority) -> List[TodoItem]:
        """Get todos by priority."""
        return [item for item in self.items if item.priority == priority]

    def update(
        self,
        todo_id: str,
        description: Optional[str] = None,
        priority: Optional[TodoPriority] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[TodoItem]:
        """Update todo item."""
        todo = self.get_by_id(todo_id)
        if todo:
            if description:
                todo.description = description
            if priority:
                todo.priority = priority
            if metadata:
                todo.metadata.update(metadata)
            todo.updated_at = datetime.utcnow()
        return todo

    def remove(self, todo_id: str) -> bool:
        """Remove todo item."""
        todo = self.get_by_id(todo_id)
        if todo:
            self.items.remove(todo)
            return True
        return False

    def mark_completed(self, todo_id: str) -> bool:
        """Mark todo as completed."""
        todo = self.get_by_id(todo_id)
        if todo:
            todo.mark_completed()
            return True
        return False

    def mark_in_progress(self, todo_id: str) -> bool:
        """Mark todo as in progress."""
        todo = self.get_by_id(todo_id)
        if todo:
            todo.mark_in_progress()
            return True
        return False

    def cancel(self, todo_id: str) -> bool:
        """Cancel todo."""
        todo = self.get_by_id(todo_id)
        if todo:
            todo.cancel()
            return True
        return False

    def get_progress(self) -> Dict[str, Any]:
        """Get overall progress statistics."""
        total = len(self.items)
        completed = len(self.get_by_status(TodoStatus.COMPLETED))
        in_progress = len(self.get_by_status(TodoStatus.IN_PROGRESS))
        pending = len(self.get_by_status(TodoStatus.PENDING))

        return {
            "total": total,
            "completed": completed,
            "in_progress": in_progress,
            "pending": pending,
            "progress_percent": (completed / total * 100) if total > 0 else 0,
        }

    def is_complete(self) -> bool:
        """Check if all todos are completed."""
        return all(
            item.status in [TodoStatus.COMPLETED, TodoStatus.CANCELLED] for item in self.items
        )

    def to_dict(self) -> List[Dict[str, Any]]:
        """Convert todolist to dict representation."""
        return [
            {
                "id": item.id,
                "description": item.description,
                "status": item.status.value,
                "priority": item.priority.value,
                "created_at": item.created_at.isoformat(),
                "updated_at": item.updated_at.isoformat() if item.updated_at else None,
                "completed_at": item.completed_at.isoformat() if item.completed_at else None,
                "metadata": item.metadata,
            }
            for item in self.items
        ]

    def from_dict(self, data: List[Dict[str, Any]]) -> "TodoList":
        """Load todolist from dict representation."""
        self.items = []
        for item_data in data:
            todo = TodoItem(
                id=item_data["id"],
                description=item_data["description"],
                status=TodoStatus(item_data["status"]),
                priority=TodoPriority(item_data["priority"]),
                created_at=datetime.fromisoformat(item_data["created_at"]),
                metadata=item_data.get("metadata", {}),
            )
            if item_data.get("updated_at"):
                todo.updated_at = datetime.fromisoformat(item_data["updated_at"])
            if item_data.get("completed_at"):
                todo.completed_at = datetime.fromisoformat(item_data["completed_at"])
            self.items.append(todo)
        return self
