"""Tests for agent-memory package."""

import json
import os
import tempfile
import time
import pytest

from agent_memory import AgentMemory, Memory, MemoryLayer, InMemoryCache, MemoryStore
from agent_memory.consolidation import consolidate_memories, content_similarity
from agent_memory.decay import decay_importance, should_decay


# ======================================================================
# Fixtures
# ======================================================================

@pytest.fixture
def tmp_json_path():
    """Temp file path for JSON storage tests."""
    fd, path = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def tmp_db_path():
    """Temp file path for SQLite storage tests."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def memory_store_json(tmp_json_path):
    return MemoryStore(persist_path=tmp_json_path, backend="json")


@pytest.fixture
def memory_store_sqlite(tmp_db_path):
    return MemoryStore(persist_path=tmp_db_path, backend="sqlite")


@pytest.fixture
def agent_memory(tmp_json_path):
    return AgentMemory(persist_path=tmp_json_path, auto_persist=True)


# ======================================================================
# Memory dataclass tests
# ======================================================================

class TestMemory:
    def test_creation_defaults(self):
        mem = Memory(content="Hello world")
        assert mem.content == "Hello world"
        assert mem.layer == MemoryLayer.SHORT_TERM
        assert mem.tags == []
        assert mem.importance == 0.5
        assert mem.created_at > 0
        assert mem.last_accessed > 0
        assert mem.access_count == 0
        assert mem.id != ""

    def test_to_dict_roundtrip(self):
        mem = Memory(
            content="test",
            layer=MemoryLayer.LONG_TERM,
            tags=["a", "b"],
            importance=0.8,
        )
        d = mem.to_dict()
        restored = Memory.from_dict(d)
        assert restored.content == mem.content
        assert restored.layer == mem.layer
        assert restored.tags == mem.tags
        assert restored.importance == mem.importance
        assert restored.id == mem.id

    def test_touch(self):
        mem = Memory(content="test")
        old_accessed = mem.last_accessed
        old_count = mem.access_count
        time.sleep(0.01)
        mem.touch()
        assert mem.last_accessed > old_accessed
        assert mem.access_count == old_count + 1


# ======================================================================
# MemoryLayer tests
# ======================================================================

class TestMemoryLayer:
    def test_short_term_ttl(self):
        assert MemoryLayer.SHORT_TERM.default_ttl_hours == 1.0

    def test_working_ttl(self):
        assert MemoryLayer.WORKING.default_ttl_hours == 24.0

    def test_long_term_no_ttl(self):
        assert MemoryLayer.LONG_TERM.default_ttl_hours == 0.0


# ======================================================================
# InMemoryCache tests
# ======================================================================

class TestInMemoryCache:
    def test_set_and_get(self):
        cache = InMemoryCache(max_size=10)
        cache.set("key1", "value1")
        assert cache.get("key1") == "value1"

    def test_get_missing(self):
        cache = InMemoryCache()
        assert cache.get("nonexistent") is None

    def test_lru_eviction(self):
        cache = InMemoryCache(max_size=2)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("c", 3)  # should evict "a"
        assert cache.get("a") is None
        assert cache.get("b") == 2
        assert cache.get("c") == 3

    def test_ttl_expiry(self):
        cache = InMemoryCache(default_ttl=0.01)  # 10ms TTL
        cache.set("expiring", "value")
        time.sleep(0.05)
        assert cache.get("expiring") is None

    def test_delete(self):
        cache = InMemoryCache()
        cache.set("key", "val")
        assert cache.delete("key") is True
        assert cache.delete("key") is False

    def test_clear(self):
        cache = InMemoryCache()
        cache.set("a", 1)
        cache.set("b", 2)
        cache.clear()
        assert cache.size == 0

    def test_cleanup_expired(self):
        cache = InMemoryCache(default_ttl=0.01)
        cache.set("a", 1)
        cache.set("b", 2, ttl=100)  # long TTL
        time.sleep(0.05)
        purged = cache.cleanup_expired()
        assert purged == 1
        assert cache.get("a") is None
        assert cache.get("b") == 2

    def test_contains(self):
        cache = InMemoryCache()
        cache.set("k", "v")
        assert "k" in cache
        assert "x" not in cache


# ======================================================================
# MemoryStore tests
# ======================================================================

class TestMemoryStoreJSON:
    def test_save_and_load_json(self, memory_store_json):
        memories = [
            Memory(content="hello", layer=MemoryLayer.SHORT_TERM),
            Memory(content="world", layer=MemoryLayer.LONG_TERM, tags=["greeting"]),
        ]
        memory_store_json.save(memories)
        loaded = memory_store_json.load()
        assert len(loaded) == 2
        assert loaded[0].content == "hello"
        assert loaded[1].content == "world"
        assert loaded[1].tags == ["greeting"]

    def test_load_empty(self, memory_store_json):
        assert memory_store_json.load() == []


class TestMemoryStoreSQLite:
    def test_save_and_load_sqlite(self, memory_store_sqlite):
        memories = [
            Memory(content="hello", layer=MemoryLayer.WORKING),
            Memory(content="world", layer=MemoryLayer.LONG_TERM),
        ]
        memory_store_sqlite.save(memories)
        loaded = memory_store_sqlite.load()
        assert len(loaded) == 2
        assert loaded[0].content == "hello"
        assert loaded[0].layer == MemoryLayer.WORKING

    def test_load_empty_sqlite(self):
        store = MemoryStore(persist_path="/tmp/nonexistent_test.db", backend="sqlite")
        # Fresh db should have no memories
        loaded = store.load()
        assert loaded == []

    def test_overwrite_sqlite(self, memory_store_sqlite):
        memories1 = [Memory(content="first")]
        memory_store_sqlite.save(memories1)
        memories2 = [Memory(content="second")]
        memory_store_sqlite.save(memories2)
        loaded = memory_store_sqlite.load()
        assert len(loaded) == 1
        assert loaded[0].content == "second"


# ======================================================================
# Decay tests
# ======================================================================

class TestDecay:
    def test_decay_with_hours(self):
        mem = Memory(content="test", importance=1.0)
        decayed = decay_importance(mem, hours_elapsed=10, decay_rate=0.05)
        assert decayed < 1.0
        assert decayed > 0.0

    def test_no_decay_zero_hours(self):
        mem = Memory(content="test", importance=0.7)
        assert decay_importance(mem, hours_elapsed=0) == 0.7

    def test_decay_clamped(self):
        mem = Memory(content="test", importance=1.0)
        decayed = decay_importance(mem, hours_elapsed=1000, decay_rate=1.0)
        assert 0.0 <= decayed <= 1.0

    def test_should_decay(self):
        mem = Memory(content="old memory")
        # Manually set created_at to be older than threshold
        mem.created_at = time.time() - 25 * 3600  # 25 hours ago
        assert should_decay(mem, hours_threshold=24) is True
        assert should_decay(mem, hours_threshold=48) is False


# ======================================================================
# Consolidation tests
# ======================================================================

class TestConsolidation:
    def test_empty_list(self):
        assert consolidate_memories([]) == []

    def test_no_overlap(self):
        mems = [
            Memory(content="apples are fruit"),
            Memory(content="cars have wheels"),
        ]
        result = consolidate_memories(mems)
        assert len(result) == 2

    def test_merge_similar(self):
        mems = [
            Memory(content="user prefers dark mode", layer=MemoryLayer.LONG_TERM, importance=0.7),
            Memory(content="user likes dark mode theme", layer=MemoryLayer.SHORT_TERM, importance=0.5),
        ]
        result = consolidate_memories(mems, overlap_threshold=0.5)
        assert len(result) == 1
        assert result[0].layer == MemoryLayer.LONG_TERM

    def test_drop_low_importance(self):
        mems = [
            Memory(content="important", importance=0.8),
            Memory(content="not important", importance=0.01),
        ]
        result = consolidate_memories(mems, min_importance=0.05)
        assert len(result) == 1
        assert result[0].content == "important"

    def test_content_similarity(self):
        a = Memory(content="the quick brown fox")
        b = Memory(content="the quick brown fox jumps")
        sim = content_similarity(a, b)
        assert sim > 0.7

    def test_content_similarity_different(self):
        a = Memory(content="python programming")
        b = Memory(content="baking cookies recipe")
        sim = content_similarity(a, b)
        assert sim < 0.3


# ======================================================================
# AgentMemory integration tests
# ======================================================================

class TestAgentMemory:
    def test_remember_and_recall(self, agent_memory):
        agent_memory.remember("User prefers dark mode", layer="long_term", tags=["preference"])
        agent_memory.remember("Current task: build web scraper", layer="working", tags=["task"])
        results = agent_memory.recall("dark mode")
        assert len(results) >= 1
        assert any("dark mode" in m.content for m in results)

    def test_three_layers(self, agent_memory):
        agent_memory.remember("short", layer="short_term")
        agent_memory.remember("working", layer="working")
        agent_memory.remember("long", layer="long_term")
        stats = agent_memory.stats()
        assert stats["total"] == 3
        assert stats["per_layer"]["short_term"] == 1
        assert stats["per_layer"]["working"] == 1
        assert stats["per_layer"]["long_term"] == 1

    def test_recall_with_layer_filter(self, agent_memory):
        agent_memory.remember("fact A", layer="long_term")
        agent_memory.remember("fact B", layer="short_term")
        results = agent_memory.recall("fact", layer="long_term")
        assert all(m.layer == MemoryLayer.LONG_TERM for m in results)

    def test_recall_with_tag_filter(self, agent_memory):
        agent_memory.remember("tagged item", tags=["important", "urgent"])
        agent_memory.remember("untagged item")
        results = agent_memory.recall("item", tags=["urgent"])
        assert len(results) == 1
        assert results[0].content == "tagged item"

    def test_consolidate(self, agent_memory):
        agent_memory.remember("user loves pizza", layer="long_term", importance=0.7)
        agent_memory.remember("user really loves pizza", layer="short_term", importance=0.5)
        result = agent_memory.consolidate(overlap_threshold=0.5)
        assert len(result) <= 2

    def test_decay(self, agent_memory):
        mem = agent_memory.remember("old memory", layer="short_term")
        mem.created_at = time.time() - 25 * 3600  # 25 hours ago
        count = agent_memory.decay_older_than(hours=24)
        assert count >= 1

    def test_forget(self, agent_memory):
        mem = agent_memory.remember("to be forgotten")
        assert len(agent_memory) == 1
        result = agent_memory.forget(mem.id)
        assert result is True
        assert len(agent_memory) == 0
        # Forgetting non-existent
        assert agent_memory.forget("nonexistent") is False

    def test_clear_layer(self, agent_memory):
        agent_memory.remember("short 1", layer="short_term")
        agent_memory.remember("short 2", layer="short_term")
        agent_memory.remember("long 1", layer="long_term")
        removed = agent_memory.clear_layer("short_term")
        assert removed == 2
        assert len(agent_memory) == 1

    def test_clear_all(self, agent_memory):
        agent_memory.remember("a")
        agent_memory.remember("b")
        agent_memory.clear_all()
        assert len(agent_memory) == 0

    def test_export_import(self, agent_memory):
        agent_memory.remember("memory 1", layer="long_term", tags=["test"])
        agent_memory.remember("memory 2", layer="working")
        state = agent_memory.export_state()
        assert state["version"] == "0.1.0"
        assert len(state["memories"]) == 2

        # Import into a fresh memory with a different persist path
        fd, new_path = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        try:
            other = AgentMemory(persist_path=new_path, auto_persist=False)
            count = other.import_state(state)
            assert count == 2
            assert len(other) == 2
        finally:
            os.unlink(new_path)

    def test_import_merge(self, agent_memory):
        agent_memory.remember("existing")
        state = agent_memory.export_state()
        # Re-import with merge=True should not duplicate
        count = agent_memory.import_state(state, merge=True)
        assert count == 0  # All IDs already exist

    def test_export_import_roundtrip_json(self, tmp_json_path):
        mem1 = AgentMemory(persist_path=tmp_json_path)
        mem1.remember("hello world", layer="long_term", tags=["greeting"])
        mem1.remember("goodbye", layer="short_term")
        state = mem1.export_state()

        # Write state to file and reload
        fd, new_path = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        try:
            mem2 = AgentMemory(persist_path=new_path)
            mem2.import_state(state, merge=False)
            results = mem2.recall("hello")
            assert len(results) >= 1
            assert results[0].content == "hello world"
        finally:
            os.unlink(new_path)

    def test_sqlite_backend(self, tmp_db_path):
        mem = AgentMemory(persist_path=tmp_db_path, backend="sqlite")
        mem.remember("sqlite test", layer="long_term")
        results = mem.recall("sqlite")
        assert len(results) >= 1

    def test_stats(self, agent_memory):
        agent_memory.remember("a", tags=["tag1", "tag2"])
        agent_memory.remember("b", tags=["tag1"])
        stats = agent_memory.stats()
        assert stats["total"] == 2
        assert "tag1" in stats["tag_cloud"]
        assert stats["tag_cloud"]["tag1"] == 2

    def test_len_and_repr(self, agent_memory):
        assert len(agent_memory) == 0
        agent_memory.remember("x")
        assert len(agent_memory) == 1
        assert "AgentMemory" in repr(agent_memory)

    def test_persistence_across_reloads(self, tmp_json_path):
        mem = AgentMemory(persist_path=tmp_json_path, auto_persist=True)
        mem.remember("persistent data", layer="long_term")
        # Reload from disk
        mem2 = AgentMemory(persist_path=tmp_json_path, auto_persist=False)
        mem2.load()
        results = mem2.recall("persistent")
        assert len(results) >= 1

    def test_recall_limit(self, agent_memory):
        for i in range(10):
            agent_memory.remember(f"item number {i}")
        results = agent_memory.recall("item", limit=3)
        assert len(results) <= 3

    def test_relevance_scoring_order(self, agent_memory):
        agent_memory.remember("python programming language", importance=0.9, layer="long_term")
        agent_memory.remember("python snake animal", importance=0.3, layer="short_term")
        results = agent_memory.recall("python programming")
        # Higher importance + keyword match should rank first
        if len(results) >= 2:
            assert results[0].importance >= results[1].importance
