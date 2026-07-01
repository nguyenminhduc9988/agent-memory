"""Auto-consolidation: merge similar memories and remove stale ones."""

from __future__ import annotations

import re
from typing import Any

from .layers import Memory, MemoryLayer


# ------------------------------------------------------------------
# Content similarity helpers
# ------------------------------------------------------------------

def _tokenise(text: str) -> set[str]:
    """Lower-case word set after stripping punctuation."""
    return set(re.findall(r"\b\w+\b", text.lower()))


def content_similarity(a: Memory, b: Memory, overlap_threshold: float = 0.8) -> float:
    """Jaccard-like word overlap ratio between two memories.

    Returns a value in [0, 1]. Values ≥ *overlap_threshold* indicate
    memories that should be merged.
    """
    tokens_a = _tokenise(a.content)
    tokens_b = _tokenise(b.content)
    if not tokens_a or not tokens_b:
        return 0.0
    intersection = tokens_a & tokens_b
    union = tokens_a | tokens_b
    return len(intersection) / len(union)


# ------------------------------------------------------------------
# Consolidation
# ------------------------------------------------------------------

def consolidate_memories(
    memories: list[Memory],
    overlap_threshold: float = 0.8,
    min_importance: float = 0.05,
) -> list[Memory]:
    """Merge similar memories and remove stale ones.

    Strategy:
    1. Sort by layer priority: long_term > working > short_term.
    2. Group memories with ≥ *overlap_threshold* content similarity.
    3. Merge each group into a single memory (keep the highest-importance
       entry, merge tags, update timestamp).
    4. Drop memories below *min_importance*.

    Args:
        memories: List of memories to consolidate.
        overlap_threshold: Content similarity threshold for merging.
        min_importance: Drop memories below this importance.

    Returns:
        New consolidated list.
    """
    if not memories:
        return []

    # Sort by layer priority (long_term is most important) then importance desc
    layer_rank = {MemoryLayer.LONG_TERM: 0, MemoryLayer.WORKING: 1, MemoryLayer.SHORT_TERM: 2}
    sorted_mems = sorted(
        memories,
        key=lambda m: (layer_rank.get(m.layer, 99), -m.importance),
    )

    used: set[int] = set()
    consolidated: list[Memory] = []

    for i, mem_a in enumerate(sorted_mems):
        if i in used:
            continue
        group = [mem_a]
        for j, mem_b in enumerate(sorted_mems):
            if j <= i or j in used:
                continue
            if content_similarity(mem_a, mem_b) >= overlap_threshold:
                group.append(mem_b)
                used.add(j)
        # Merge group
        if len(group) == 1:
            merged = group[0]
        else:
            merged = _merge_group(group)
        used.add(i)

        if merged.importance >= min_importance:
            consolidated.append(merged)

    return consolidated


def _merge_group(group: list[Memory]) -> Memory:
    """Merge a group of similar memories into one."""
    primary = max(group, key=lambda m: m.importance)
    all_tags: set[str] = set(primary.tags)
    for m in group:
        if m is not primary:
            all_tags.update(m.tags)
    # Boost importance slightly for consolidated memory
    new_importance = min(1.0, primary.importance + 0.1 * (len(group) - 1))
    merged = Memory(
        content=primary.content,
        layer=primary.layer,
        tags=sorted(all_tags),
        memory_type=primary.memory_type,
        importance=new_importance,
        metadata={**primary.metadata, "consolidated_from": len(group)},
    )
    return merged
