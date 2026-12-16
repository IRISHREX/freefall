"""Agent strategy interfaces for turn context preparation, reflection, and recovery."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from .memory import MemoryProvider
from .tasks import TaskNode


@dataclass(frozen=True)
class AgentTurnContext:
    """Structured context passed to an AgentStrategy before each planner turn."""

    goal: str
    turn_index: int
    max_turns: int
    platform: str
    dry_run: bool
    active_task: TaskNode | None = None
    memory_hint: str = ""
    history_hint: str = ""


@dataclass(frozen=True)
class AgentOutcome:
    """Structured summary of an agent run."""

    completed: bool
    summary: str
    steps_taken: int = 0
    reflection: str = ""
    extra_hints: tuple[str, ...] = field(default_factory=tuple)


@runtime_checkable
class AgentStrategy(Protocol):
    """Pluggable policy for context enrichment, turn reflection, and retry decisions."""

    def prepare_context(self, ctx: AgentTurnContext, memory: MemoryProvider | None = None) -> list[str]:
        """Return additional planner hints (e.g. recalled memory, active sub-task)."""
        ...

    def on_turn_complete(
        self,
        ctx: AgentTurnContext,
        *,
        acted: bool,
        error: str = "",
        memory: MemoryProvider | None = None,
    ) -> AgentOutcome | None:
        """Inspect turn results and optionally record episodic memory or return an early outcome."""
        ...

    def should_retry(self, ctx: AgentTurnContext, *, error: str) -> bool:
        """Decide whether a failed turn should be retried."""
        ...


class DefaultAgentStrategy:
    """Baseline AgentStrategy that enriches context from MemoryProvider and TaskNode."""

    def prepare_context(self, ctx: AgentTurnContext, memory: MemoryProvider | None = None) -> list[str]:
        hints: list[str] = []
        if ctx.active_task is not None:
            hints.append(f"Active task #{ctx.active_task.id}: {ctx.active_task.title} (status={ctx.active_task.status})")
        if memory is not None and not ctx.memory_hint:
            recalled = memory.format_hint(limit=5)
            if recalled:
                hints.append(recalled)
        return hints

    def on_turn_complete(
        self,
        ctx: AgentTurnContext,
        *,
        acted: bool,
        error: str = "",
        memory: MemoryProvider | None = None,
    ) -> AgentOutcome | None:
        if memory is not None and (acted or error):
            status = f"error={error}" if error else "acted"
            memory.remember(
                f"Turn {ctx.turn_index + 1} for {ctx.goal!r}: {status}",
                kind="episodic",
                scope="session",
            )
        return None

    def should_retry(self, ctx: AgentTurnContext, *, error: str) -> bool:
        return bool(error) and ctx.turn_index + 1 < ctx.max_turns
