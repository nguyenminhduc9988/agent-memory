"""Time-based decay scoring for memories."""

from __future__ import annotations

import time
import math

from .layers import Memory


def decay_importance(
    memory: Memory,
    hours_elapsed: float | None = None,
    decay_rate: float = 0.05,
) -> float:
    """Calculate decayed importance score.

    Uses exponential decay: ``importance * e^(-rate * hours)``.

    Args:
        memory: The memory to evaluate.
        hours_elapsed: Override elapsed hours since creation. ``None`` = compute
            from ``memory.created_at``.
        decay_rate: Hourly decay rate (default 0.05 → ~5 % per hour).

    Returns:
        The new importance score (clamped to [0, 1]).
    """
    if hours_elapsed is None:
        hours_elapsed = (time.time() - memory.created_at) / 3600.0
    if hours_elapsed <= 0:
        return memory.importance
    new_importance = memory.importance * math.exp(-decay_rate * hours_elapsed)
    return max(0.0, min(1.0, new_importance))


def should_decay(memory: Memory, hours_threshold: float) -> bool:
    """Check whether a memory is older than *hours_threshold*.

    Short-term and working memories decay more aggressively.
    """
    elapsed = (time.time() - memory.created_at) / 3600.0
    return elapsed >= hours_threshold
