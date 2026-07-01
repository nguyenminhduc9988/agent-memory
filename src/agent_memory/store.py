"""File-backed storage for memories (JSON and optional SQLite)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from .layers import Memory


class MemoryStore:
    """Persistent storage backend.

    Supports JSON file storage (default) and optional SQLite.

    Args:
        persist_path: Path to the JSON file for JSON storage, or SQLite
            database file (when ``backend="sqlite"``).
        backend: ``"json"`` or ``"sqlite"``.
    """

    def __init__(self, persist_path: str | Path = "memory.json", backend: str = "json") -> None:
        self._path = Path(persist_path)
        self._backend = backend
        if backend == "sqlite":
            self._init_sqlite()

    # ------------------------------------------------------------------
    # JSON backend
    # ------------------------------------------------------------------

    def save_json(self, memories: list[Memory]) -> None:
        """Write all memories to a JSON file."""
        data = [m.to_dict() for m in memories]
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self._path)

    def load_json(self) -> list[Memory]:
        """Load memories from a JSON file. Returns empty list if missing."""
        if not self._path.exists():
            return []
        text = self._path.read_text(encoding="utf-8")
        if not text.strip():
            return []
        data = json.loads(text)
        return [Memory.from_dict(d) for d in data]

    # ------------------------------------------------------------------
    # SQLite backend
    # ------------------------------------------------------------------

    def _init_sqlite(self) -> None:
        """Create the SQLite table if it doesn't exist."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(self._path)) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    layer TEXT NOT NULL,
                    tags TEXT DEFAULT '[]',
                    memory_type TEXT DEFAULT 'general',
                    importance REAL DEFAULT 0.5,
                    created_at REAL DEFAULT 0,
                    last_accessed REAL DEFAULT 0,
                    access_count INTEGER DEFAULT 0,
                    metadata TEXT DEFAULT '{}'
                )
                """
            )

    def save_sqlite(self, memories: list[Memory]) -> None:
        """Replace all rows in the SQLite table."""
        with sqlite3.connect(str(self._path)) as conn:
            conn.execute("DELETE FROM memories")
            conn.executemany(
                """
                INSERT INTO memories
                    (id, content, layer, tags, memory_type, importance,
                     created_at, last_accessed, access_count, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        m.id,
                        m.content,
                        m.layer.value,
                        json.dumps(m.tags),
                        m.memory_type,
                        m.importance,
                        m.created_at,
                        m.last_accessed,
                        m.access_count,
                        json.dumps(m.metadata),
                    )
                    for m in memories
                ],
            )

    def load_sqlite(self) -> list[Memory]:
        """Load all memories from SQLite."""
        if not self._path.exists():
            return []
        with sqlite3.connect(str(self._path)) as conn:
            rows = conn.execute("SELECT * FROM memories").fetchall()
        memories = []
        for row in rows:
            d = {
                "id": row[0],
                "content": row[1],
                "layer": row[2],
                "tags": json.loads(row[3]),
                "memory_type": row[4],
                "importance": row[5],
                "created_at": row[6],
                "last_accessed": row[7],
                "access_count": row[8],
                "metadata": json.loads(row[9]),
            }
            memories.append(Memory.from_dict(d))
        return memories

    # ------------------------------------------------------------------
    # Generic interface
    # ------------------------------------------------------------------

    def save(self, memories: list[Memory]) -> None:
        """Persist memories using the configured backend."""
        if self._backend == "sqlite":
            self.save_sqlite(memories)
        else:
            self.save_json(memories)

    def load(self) -> list[Memory]:
        """Load memories using the configured backend."""
        if self._backend == "sqlite":
            return self.load_sqlite()
        return self.load_json()
