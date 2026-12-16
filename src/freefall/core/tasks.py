"""Task engine interfaces and hierarchical/dependency-aware SQLite task store."""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

VALID_STATUSES = frozenset({"queued", "active", "blocked", "done", "failed"})

_TASK_ENGINE_SCHEMA = """
CREATE TABLE IF NOT EXISTS task_nodes (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  title TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('queued','active','blocked','done','failed')),
  parent_id INTEGER,
  depends_on TEXT NOT NULL DEFAULT '[]',
  result TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS task_notes (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  task_id INTEGER NOT NULL,
  text TEXT NOT NULL,
  created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS task_notes_by_task ON task_notes(task_id, id);
"""


@dataclass(frozen=True)
class TaskNode:
    """A task or sub-task with optional parent and dependency links."""

    id: int
    title: str
    status: str
    parent_id: int | None = None
    depends_on: tuple[int, ...] = ()
    result: str = ""
    notes: tuple[str, ...] = field(default_factory=tuple)


@runtime_checkable
class TaskEngine(Protocol):
    """Abstract task lifecycle manager supporting hierarchies and dependencies."""

    def create_task(
        self,
        title: str,
        *,
        parent_id: int | None = None,
        depends_on: tuple[int, ...] = (),
        activate: bool = False,
    ) -> TaskNode:
        """Create a new task node and optionally activate it."""
        ...

    def get_task(self, task_id: int) -> TaskNode | None:
        """Fetch a task node by ID."""
        ...

    def active_task(self) -> TaskNode | None:
        """Return the currently active task, if any."""
        ...

    def update_status(self, task_id: int, status: str, *, result: str = "") -> TaskNode | None:
        """Transition a task's status (queued, active, blocked, done, failed)."""
        ...

    def add_note(self, task_id: int, text: str) -> None:
        """Attach a progress or diagnostic note to a task."""
        ...

    def list_tasks(self, *, status: str | None = None, parent_id: int | None = None) -> list[TaskNode]:
        """List tasks filtered optionally by status or parent_id."""
        ...

    def next_ready_task(self) -> TaskNode | None:
        """Return the oldest queued task whose dependencies are all 'done'."""
        ...


class SQLiteTaskEngine:
    """SQLite-backed TaskEngine supporting sub-tasks and dependency ordering."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        in_memory = str(path) == ":memory:"
        if not in_memory:
            Path(path).parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.executescript(_TASK_ENGINE_SCHEMA)

    def close(self) -> None:
        self.db.close()

    def _notes_for(self, task_id: int) -> tuple[str, ...]:
        rows = self.db.execute("SELECT text FROM task_notes WHERE task_id = ? ORDER BY id", (task_id,)).fetchall()
        return tuple(r[0] for r in rows)

    def _row_to_node(self, r) -> TaskNode:
        deps = tuple(json.loads(r[4])) if r[4] else ()
        return TaskNode(
            id=r[0],
            title=r[1],
            status=r[2],
            parent_id=r[3],
            depends_on=deps,
            result=r[5],
            notes=self._notes_for(r[0]),
        )

    def _deactivate_all(self, now: float) -> None:
        self.db.execute("UPDATE task_nodes SET status='queued', updated_at=? WHERE status='active'", (now,))

    def create_task(
        self,
        title: str,
        *,
        parent_id: int | None = None,
        depends_on: tuple[int, ...] = (),
        activate: bool = False,
    ) -> TaskNode:
        now = time.time()
        status = "queued"
        if activate or self.active_task() is None:
            if not depends_on:
                self._deactivate_all(now)
                status = "active"
        cur = self.db.execute(
            "INSERT INTO task_nodes (title, status, parent_id, depends_on, result, created_at, updated_at) "
            "VALUES (?,?,?,?,?,?,?)",
            (title, status, parent_id, json.dumps(list(depends_on)), "", now, now),
        )
        self.db.commit()
        node = self.get_task(cur.lastrowid)
        assert node is not None
        return node

    def get_task(self, task_id: int) -> TaskNode | None:
        r = self.db.execute(
            "SELECT id, title, status, parent_id, depends_on, result FROM task_nodes WHERE id=?",
            (task_id,),
        ).fetchone()
        return self._row_to_node(r) if r else None

    def active_task(self) -> TaskNode | None:
        r = self.db.execute(
            "SELECT id, title, status, parent_id, depends_on, result "
            "FROM task_nodes WHERE status='active' ORDER BY updated_at DESC LIMIT 1"
        ).fetchone()
        return self._row_to_node(r) if r else None

    def update_status(self, task_id: int, status: str, *, result: str = "") -> TaskNode | None:
        if status not in VALID_STATUSES:
            raise ValueError(f"invalid task status: {status!r}")
        if self.get_task(task_id) is None:
            return None
        now = time.time()
        if status == "active":
            self._deactivate_all(now)
        self.db.execute(
            "UPDATE task_nodes SET status=?, result=CASE WHEN ?='' THEN result ELSE ? END, updated_at=? WHERE id=?",
            (status, result, result, now, task_id),
        )
        self.db.commit()
        return self.get_task(task_id)

    def add_note(self, task_id: int, text: str) -> None:
        if self.get_task(task_id) is None:
            return
        self.db.execute(
            "INSERT INTO task_notes (task_id, text, created_at) VALUES (?,?,?)",
            (task_id, text, time.time()),
        )
        self.db.commit()

    def list_tasks(self, *, status: str | None = None, parent_id: int | None = None) -> list[TaskNode]:
        clauses = ["1=1"]
        params: list[object] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if parent_id is not None:
            clauses.append("parent_id = ?")
            params.append(parent_id)
        sql = (
            f"SELECT id, title, status, parent_id, depends_on, result "
            f"FROM task_nodes WHERE {' AND '.join(clauses)} ORDER BY id"
        )
        return [self._row_to_node(r) for r in self.db.execute(sql, params).fetchall()]

    def next_ready_task(self) -> TaskNode | None:
        done_ids = {r[0] for r in self.db.execute("SELECT id FROM task_nodes WHERE status='done'").fetchall()}
        for task in self.list_tasks(status="queued"):
            if all(dep in done_ids for dep in task.depends_on):
                return task
        return None
