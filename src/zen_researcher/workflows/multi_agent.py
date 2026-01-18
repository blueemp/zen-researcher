"""Multi-agent collaboration system."""

from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime
import asyncio


class AgentRole(Enum):
    """Types of agents."""

    RESEARCHER = "researcher"
    ANALYZER = "analyzer"
    SYNTHESIZER = "synthesizer"
    VALIDATOR = "validator"
    COORDINATOR = "coordinator"


class AgentStatus(Enum):
    """Agent execution status."""

    IDLE = "idle"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    WAITING = "waiting"


@dataclass
class AgentTask:
    """A task assigned to an agent."""

    task_id: str
    description: str
    agent_role: AgentRole
    status: AgentStatus = AgentStatus.IDLE
    result: Optional[Any] = None
    error: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def mark_started(self):
        """Mark task as started."""
        self.status = AgentStatus.RUNNING
        self.started_at = datetime.utcnow()

    def mark_completed(self, result: Any):
        """Mark task as completed."""
        self.status = AgentStatus.COMPLETED
        self.result = result
        self.completed_at = datetime.utcnow()

    def mark_failed(self, error: str):
        """Mark task as failed."""
        self.status = AgentStatus.FAILED
        self.error = error
        self.completed_at = datetime.utcnow()


@dataclass
class AgentMessage:
    """A message between agents."""

    from_agent: AgentRole
    to_agent: AgentRole
    content: str
    message_type: str
    timestamp: datetime = field(default_factory=datetime.utcnow)


class MultiAgentOrchestrator:
    """Orchestrates multiple agents for complex research workflows."""

    def __init__(self):
        self.agents: Dict[AgentRole, Callable] = {}
        self.message_bus: List[AgentMessage] = []
        self.tasks: List[AgentTask] = []
        self.task_counter = 0

    def register_agent(
        self,
        role: AgentRole,
        agent: Callable,
    ):
        """Register an agent with the orchestrator."""
        self.agents[role] = agent

    async def create_task(
        self,
        description: str,
        agent_role: AgentRole,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> AgentTask:
        """Create and assign a task to an agent."""
        self.task_counter += 1
        task = AgentTask(
            task_id=f"task_{self.task_counter}",
            description=description,
            agent_role=agent_role,
            metadata=metadata or {},
        )
        self.tasks.append(task)

        return task

    async def send_message(
        self,
        from_agent: AgentRole,
        to_agent: AgentRole,
        content: str,
        message_type: str = "info",
    ):
        """Send a message between agents."""
        message = AgentMessage(
            from_agent=from_agent,
            to_agent=to_agent,
            content=content,
            message_type=message_type,
        )
        self.message_bus.append(message)

    async def execute_task(self, task: AgentTask) -> Any:
        """Execute a task by the assigned agent."""
        agent_func = self.agents.get(task.agent_role)

        if not agent_func:
            raise ValueError(f"No agent registered for role: {task.agent_role}")

        task.mark_started()

        try:
            result = await agent_func(task)
            task.mark_completed(result)
            return result
        except Exception as e:
            task.mark_failed(str(e))
            raise

    async def execute_workflow(
        self,
        workflow_name: str,
        tasks_config: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Execute a multi-agent workflow."""
        workflow_results = {
            "workflow": workflow_name,
            "tasks_completed": 0,
            "tasks_failed": 0,
            "total_time": 0,
            "results": {},
        }

        start_time = datetime.utcnow()

        for task_config in tasks_config:
            task = await self.create_task(
                description=task_config["description"],
                agent_role=AgentRole(task_config["agent_role"]),
                metadata=task_config.get("metadata", {}),
            )

            await self.send_message(
                from_agent=AgentRole.COORDINATOR,
                to_agent=task.agent_role,
                content=f"Executing: {task.description}",
                message_type="task_assignment",
            )

            try:
                result = await self.execute_task(task)

                workflow_results["results"][task.task_id] = result
                workflow_results["tasks_completed"] += 1

                await self.send_message(
                    from_agent=task.agent_role,
                    to_agent=AgentRole.COORDINATOR,
                    content=f"Completed: {task.description}",
                    message_type="task_completion",
                )

            except Exception as e:
                workflow_results["tasks_failed"] += 1
                await self.send_message(
                    from_agent=task.agent_role,
                    to_agent=AgentRole.COORDINATOR,
                    content=f"Failed: {task.description} - {e}",
                    message_type="task_failure",
                )

        end_time = datetime.utcnow()
        workflow_results["total_time"] = (end_time - start_time).total_seconds()

        return workflow_results

    def get_task_status(self, task_id: str) -> Optional[AgentTask]:
        """Get the status of a specific task."""
        for task in self.tasks:
            if task.task_id == task_id:
                return task
        return None

    def get_messages(
        self,
        from_agent: Optional[AgentRole] = None,
        to_agent: Optional[AgentRole] = None,
    ) -> List[AgentMessage]:
        """Get messages between agents."""
        messages = self.message_bus

        if from_agent:
            messages = [m for m in messages if m.from_agent == from_agent]

        if to_agent:
            messages = [m for m in messages if m.to_agent == to_agent]

        if from_agent and to_agent:
            messages = [
                m for m in messages if m.from_agent == from_agent and m.to_agent == to_agent
            ]

        return messages

    def get_workflow_summary(self) -> Dict[str, Any]:
        """Get a summary of all executed tasks."""
        completed = [t for t in self.tasks if t.status == AgentStatus.COMPLETED]
        failed = [t for t in self.tasks if t.status == AgentStatus.FAILED]
        running = [t for t in self.tasks if t.status == AgentStatus.RUNNING]

        return {
            "total_tasks": len(self.tasks),
            "completed": len(completed),
            "failed": len(failed),
            "running": len(running),
            "idle": len(self.tasks) - len(completed) - len(failed) - len(running),
            "messages_sent": len(self.message_bus),
        }
