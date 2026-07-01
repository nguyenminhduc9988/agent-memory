"""Memory layers: short_term, working, long_term."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class MemoryLayer(str, Enum):
    """Supported memory layers with default TTL values."""

    SHORT_TERM = "short_term"
    WORKING = "working"
    LONG_TERM = "long_term"

    @property
    def default_ttl_hours(self) -> float:
        """Default time-to-live in hours for each layer."""
        return {
            MemoryLayer.SHORT_TERM: 1.0,
            MemoryLayer.WORKING: 24.0,
            MemoryLayer.LONG_TERM: 0.0,  # no auto-expiry
        }[self]

    @property
    def default_ttl_seconds(self) -> float:
        return self.default_ttl_hours * 3600.0


@dataclass
class Memory:
    """A single memory entry.

    Attributes:
        content: The text/content of the memory.
        layer: Which memory layer this belongs to.
        tags: Optional list of tags for categorisation.
        memory_type: Optional type category (e.g. "fact", "event", "preference").
        importance: 0.0 – 1.0 importance score.
        created_at: Unix timestamp of creation.
        last_accessed: Unix timestamp of last access.
        access_count: Number of times recalled.
        metadata: Arbitrary extra data.
    """

    content: str
    layer: MemoryLayer = MemoryLayer.SHORT_TERM
    tags: list[str] = field(default_factory=list)
    memory_type: str = "general"
    importance: float = 0.5
    created_at: float = 0.0
    last_accessed: float = 0.0
    access_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    id: str = ""

    def __post_init__(self) -> None:
        import time

        now = time.time()
        if self.created_at == 0.0:
            self.created_at = now
        if self.last_accessed == 0.0:
            self.last_accessed = now
        if not self.id:
            self.id = f"{self.layer.value}_{now}_{id(self)}"

    def touch(self) -> None:
        """Update last_accessed and access_count."""
        import time

        self.last_accessed = time.time()
        self.access_count += 1

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dict for persistence."""
        return {
            "id": self.id,
            "content": self.content,
            "layer": self.layer.value,
            "tags": self.tags,
            "memory_type": self.memory_type,
            "importance": self.importance,
            "created_at": self.created_at,
            "last_accessed": self.last_accessed,
            "access_count": self.access_count,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Memory:
        """Deserialise from a plain dict."""
        layer = MemoryLayer(data["layer"])
        mem = cls(
            content=data["content"],
            layer=layer,
            tags=data.get("tags", []),
            memory_type=data.get("memory_type", "general"),
            importance=data.get("importance", 0.5),
            created_at=data.get("created_at", 0.0),
            last_accessed=data.get("last_accessed", 0.0),
            access_count=data.get("access_count", 0),
            metadata=data.get("metadata", {}),
            id=data.get("id", ""),
        )
        return mem

    def __repr__(self) -> str:
        return (
            f"Memory(id={self.id!r}, layer={self.layer.value}, "
            f"content={self.content!r:.60}, importance={self.importance})"
        )
