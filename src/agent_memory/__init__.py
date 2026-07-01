"""agent-memory: In-memory + file-based memory system for AI agents."""

from .memory import AgentMemory, Memory
from .layers import MemoryLayer
from .cache import InMemoryCache
from .store import MemoryStore
from .consolidation import consolidate_memories
from .decay import decay_importance

__version__ = "0.1.0"
__all__ = [
    "AgentMemory",
    "Memory",
    "MemoryLayer",
    "InMemoryCache",
    "MemoryStore",
    "consolidate_memories",
    "decay_importance",
]
