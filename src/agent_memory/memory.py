"""AgentMemory — main class for multi-layer AI agent memory."""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from .cache import InMemoryCache
from .consolidation import consolidate_memories
from .decay import decay_importance, should_decay
from .layers import Memory, MemoryLayer
from .store import MemoryStore


class AgentMemory:
    """Multi-layer memory system for AI agents.

    Args:
        persist_path: File path for persistence (JSON or SQLite).
        backend: ``"json"`` or ``"sqlite"``.
        cache_size: Max entries in the in-memory LRU cache.
        auto_persist: If ``True``, automatically save after every mutation.
    """

    def __init__(
        self,
        persist_path: str | Path = "memory.json",
        backend: str = "json",
        cache_size: int = 1024,
        auto_persist: bool = True,
    ) -> None:
        self._store = MemoryStore(persist_path, backend)
        self._cache = InMemoryCache(max_size=cache_size, default_ttl=3600.0)
        self._memories: list[Memory] = self._store.load()
        self._auto_persist = auto_persist

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def remember(
        self,
        content: str,
        layer: str = "short_term",
        tags: list[str] | None = None,
        memory_type: str = "general",
        importance: float = 0.5,
        metadata: dict[str, Any] | None = None,
    ) -> Memory:
        """Store a new memory.

        Args:
            content: The text content to remember.
            layer: ``"short_term"``, ``"working"``, or ``"long_term"``.
            tags: Optional categorisation tags.
            memory_type: Type category (e.g. "fact", "event").
            importance: 0.0–1.0 importance score.
            metadata: Arbitrary extra data.

        Returns:
            The created ``Memory`` object.
        """
        layer_enum = MemoryLayer(layer)
        mem = Memory(
            content=content,
            layer=layer_enum,
            tags=tags or [],
            memory_type=memory_type,
            importance=importance,
            metadata=metadata or {},
        )
        self._memories.append(mem)
        self._cache.set(mem.id, mem)
        self._maybe_persist()
        return mem

    # ------------------------------------------------------------------
    # Read / Recall
    # ------------------------------------------------------------------

    def recall(
        self,
        query: str,
        layer: str | None = None,
        tags: list[str] | None = None,
        limit: int = 10,
        min_score: float = 0.0,
    ) -> list[Memory]:
        """Search memories by relevance to *query*.

        Scoring combines keyword match, recency, importance, and access count.

        Args:
            query: Search text.
            layer: Optional layer filter.
            tags: Optional tag filter (memories must have at least one matching tag).
            limit: Max results.
            min_score: Minimum relevance score threshold.

        Returns:
            List of ``Memory`` objects sorted by relevance (highest first).
        """
        query_tokens = set(re.findall(r"\b\w+\b", query.lower()))
        now = time.time()

        scored: list[tuple[float, Memory]] = []
        for mem in self._memories:
            if layer and mem.layer.value != layer:
                continue
            if tags and not (set(tags) & set(mem.tags)):
                continue

            score = self._relevance_score(mem, query_tokens, now)
            if score >= min_score:
                scored.append((score, mem))
                mem.touch()

        scored.sort(key=lambda x: x[0], reverse=True)
        return [m for _, m in scored[:limit]]

    def _relevance_score(self, mem: Memory, query_tokens: set[str], now: float) -> float:
        """Calculate relevance score: keyword match + recency + importance + access."""
        mem_tokens = set(re.findall(r"\b\w+\b", mem.content.lower()))
        if not query_tokens or not mem_tokens:
            keyword = 0.0
        else:
            keyword = len(query_tokens & mem_tokens) / len(query_tokens | mem_tokens)

        age_hours = (now - mem.created_at) / 3600.0
        recency = 1.0 / (1.0 + age_hours)

        # Normalise access count (log scale)
        access = math.log1p(mem.access_count) / 10.0

        return 0.4 * keyword + 0.25 * recency + 0.25 * mem.importance + 0.1 * access

    # ------------------------------------------------------------------
    # Consolidation
    # ------------------------------------------------------------------

    def consolidate(
        self,
        overlap_threshold: float = 0.8,
        min_importance: float = 0.05,
    ) -> list[Memory]:
        """Merge similar memories and remove stale ones.

        Returns the consolidated memory list.
        """
        self._memories = consolidate_memories(
            self._memories,
            overlap_threshold=overlap_threshold,
            min_importance=min_importance,
        )
        self._maybe_persist()
        return self._memories

    # ------------------------------------------------------------------
    # Decay
    # ------------------------------------------------------------------

    def decay_older_than(self, hours: float = 24.0, decay_rate: float = 0.05) -> int:
        """Reduce importance of memories older than *hours*.

        Short-term memories decay 3× faster than long-term.

        Returns:
            Count of memories that were decayed.
        """
        count = 0
        for mem in self._memories:
            if should_decay(mem, hours):
                rate = decay_rate * 3 if mem.layer == MemoryLayer.SHORT_TERM else decay_rate
                mem.importance = decay_importance(mem, decay_rate=rate)
                count += 1
        self._maybe_persist()
        return count

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    def forget(self, memory_id: str) -> bool:
        """Remove a memory by ID. Returns ``True`` if found and removed."""
        before = len(self._memories)
        self._memories = [m for m in self._memories if m.id != memory_id]
        self._cache.delete(memory_id)
        removed = len(self._memories) < before
        if removed:
            self._maybe_persist()
        return removed

    def clear_layer(self, layer: str) -> int:
        """Remove all memories from a given layer. Returns count removed."""
        layer_enum = MemoryLayer(layer)
        before = len(self._memories)
        self._memories = [m for m in self._memories if m.layer != layer_enum]
        return before - len(self._memories)

    def clear_all(self) -> None:
        """Remove all memories."""
        self._memories.clear()
        self._cache.clear()
        self._maybe_persist()

    # ------------------------------------------------------------------
    # Export / Import
    # ------------------------------------------------------------------

    def export_state(self) -> dict[str, Any]:
        """Export full memory state as a serialisable dict."""
        return {
            "version": "0.1.0",
            "exported_at": time.time(),
            "memories": [m.to_dict() for m in self._memories],
        }

    def import_state(self, data: dict[str, Any], merge: bool = True) -> int:
        """Import memories from a dict (as produced by ``export_state``).

        Args:
            data: The exported state dict.
            merge: If ``True``, add to existing memories. Otherwise replace.

        Returns:
            Number of memories imported.
        """
        imported = [Memory.from_dict(d) for d in data.get("memories", [])]
        if merge:
            existing_ids = {m.id for m in self._memories}
            new = [m for m in imported if m.id not in existing_ids]
            self._memories.extend(new)
            count = len(new)
        else:
            self._memories = imported
            count = len(imported)
        self._maybe_persist()
        return count

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self) -> None:
        """Force-persist memories to disk."""
        self._store.save(self._memories)

    def load(self) -> list[Memory]:
        """Reload memories from disk, replacing in-memory state."""
        self._memories = self._store.load()
        self._cache.clear()
        return self._memories

    def _maybe_persist(self) -> None:
        if self._auto_persist:
            self.save()

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        """Return memory statistics."""
        layer_counts: Counter[str] = Counter()
        tag_counts: Counter[str] = Counter()
        type_counts: Counter[str] = Counter()

        for m in self._memories:
            layer_counts[m.layer.value] += 1
            for t in m.tags:
                tag_counts[t] += 1
            type_counts[m.memory_type] += 1

        return {
            "total": len(self._memories),
            "per_layer": dict(layer_counts),
            "per_type": dict(type_counts),
            "tag_cloud": dict(tag_counts.most_common(20)),
            "cache_size": self._cache.size,
        }

    # ------------------------------------------------------------------
    # Dunder
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._memories)

    def __repr__(self) -> str:
        return f"AgentMemory(memories={len(self._memories)})"


# Need math at module scope for _relevance_score
import math  # noqa: E402
