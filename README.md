# 🧠 agent-memory

> In-memory + file-based memory system for AI agents with multi-layer architecture.

[![CI](https://github.com/nguyenminhduc9988/agent-memory/actions/workflows/ci.yml/badge.svg)](https://github.com/nguyenminhduc9988/agent-memory/actions/workflows/ci.yml)
[![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

## Features

- **Three memory layers** — `short_term` (TTL ~1hr), `working` (session), `long_term` (persistent)
- **In-memory LRU cache** with TTL for fast recall
- **JSON file persistence** (and optional SQLite)
- **Tag-based filtering** and type categories
- **Relevance scoring** — keyword match + recency + importance + access count
- **Auto-consolidation** — merge memories with >80% content overlap
- **Time-based decay** — reduce importance scores over time
- **Export/Import** — serialise full memory state for snapshots
- **Memory statistics** — total count, per-layer breakdown, tag cloud
- **Zero dependencies** — Python stdlib only (`json`, `sqlite3`)

## Installation

```bash
pip install agent-memory
```

Or from source:

```bash
git clone https://github.com/nguyenminhduc9988/agent-memory.git
cd agent-memory
pip install -e .
```

## Quick Start

```python
from agent_memory import AgentMemory

mem = AgentMemory(persist_path="./memory.json")

# Store in different layers
mem.remember("User prefers dark mode", layer="long_term", tags=["preference", "ui"])
mem.remember("Current task: build web scraper", layer="working", tags=["task"])
mem.remember("User just said 'hello'", layer="short_term")

# Recall with search
results = mem.recall("dark mode preferences")
for m in results:
    print(f"[{m.layer.value}] {m.content} (importance={m.importance:.2f})")

# Consolidate: merge similar memories, remove stale ones
consolidated = mem.consolidate()

# Decay: reduce importance of old memories
mem.decay_older_than(hours=24)

# Statistics
print(mem.stats())
# {'total': 3, 'per_layer': {'long_term': 1, 'working': 1, 'short_term': 1}, ...}
```

## Memory Layers

| Layer | TTL | Use Case |
|-------|-----|----------|
| `short_term` | ~1 hour | Conversation turns, ephemeral context |
| `working` | ~24 hours | Session tasks, intermediate state |
| `long_term` | No expiry | User preferences, learned facts |

## API Reference

### `AgentMemory(persist_path, backend, cache_size, auto_persist)`

Main memory interface.

| Method | Description |
|--------|-------------|
| `remember(content, layer, tags, ...)` | Store a new memory |
| `recall(query, layer, tags, limit)` | Search memories by relevance |
| `consolidate(overlap_threshold)` | Merge similar & remove stale |
| `decay_older_than(hours, decay_rate)` | Reduce importance of old memories |
| `forget(memory_id)` | Remove a specific memory |
| `clear_layer(layer)` | Remove all memories from a layer |
| `clear_all()` | Remove everything |
| `export_state()` | Export full state as dict |
| `import_state(data, merge)` | Import memories |
| `save()` / `load()` | Manual persistence control |
| `stats()` | Memory statistics and tag cloud |

### `Memory` object

```python
Memory(
    content="...",
    layer=MemoryLayer.LONG_TERM,
    tags=["tag1"],
    memory_type="general",
    importance=0.5,
    metadata={},
)
```

## Persistence Backends

### JSON (default)

```python
mem = AgentMemory(persist_path="./memory.json")
```

### SQLite

```python
mem = AgentMemory(persist_path="./memory.db", backend="sqlite")
```

## Development

```bash
# Install in development mode
pip install -e .

# Run tests
python -m pytest tests/ -v

# Run tests with coverage
pip install coverage
python -m coverage run -m pytest tests/ -v
python -m coverage report -m
```

## Architecture

```
src/agent_memory/
├── __init__.py       # Package exports
├── memory.py         # AgentMemory — main orchestrator
├── store.py          # MemoryStore — JSON/SQLite persistence
├── cache.py          # InMemoryCache — LRU with TTL
├── layers.py         # MemoryLayer enum + Memory dataclass
├── consolidation.py  # Auto-merge similar memories
└── decay.py          # Time-based decay scoring
```

## License

MIT — see [LICENSE](LICENSE).

---

<p align="center">
  <a href="https://bigwinner.work">BigWinner.work</a> ·
  <a href="https://discord.gg/bigwinner">Discord</a>
</p>
