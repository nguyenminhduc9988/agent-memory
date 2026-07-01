"""In-memory LRU cache with TTL expiration."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Any


class InMemoryCache:
    """Thread-safe LRU cache with per-entry TTL expiration.

    Args:
        max_size: Maximum number of entries before eviction.
        default_ttl: Default time-to-live in seconds (0 = no expiry).
    """

    def __init__(self, max_size: int = 1024, default_ttl: float = 3600.0) -> None:
        self._max_size = max_size
        self._default_ttl = default_ttl
        self._store: OrderedDict[str, tuple[Any, float, float]] = OrderedDict()
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def get(self, key: str) -> Any | None:
        """Return value for *key* if present and not expired, else ``None``."""
        with self._lock:
            if key not in self._store:
                return None
            value, expires_at, _ = self._store[key]
            if expires_at > 0 and time.monotonic() > expires_at:
                del self._store[key]
                return None
            self._store.move_to_end(key)
            self._store[key] = (value, expires_at, time.monotonic())
            return value

    def set(self, key: str, value: Any, ttl: float | None = None) -> None:
        """Store *value* under *key* with optional per-entry *ttl*."""
        ttl = ttl if ttl is not None else self._default_ttl
        expires_at = time.monotonic() + ttl if ttl > 0 else 0.0
        with self._lock:
            if key in self._store:
                del self._store[key]
            elif len(self._store) >= self._max_size:
                self._store.popitem(last=False)  # evict LRU
            self._store[key] = (value, expires_at, time.monotonic())

    def delete(self, key: str) -> bool:
        """Remove *key*. Returns ``True`` if it existed."""
        with self._lock:
            if key in self._store:
                del self._store[key]
                return True
            return False

    def clear(self) -> None:
        """Remove all entries."""
        with self._lock:
            self._store.clear()

    def cleanup_expired(self) -> int:
        """Purge all expired entries. Returns count of purged items."""
        now = time.monotonic()
        purged = 0
        with self._lock:
            expired_keys = [
                k for k, (_, exp, _) in self._store.items() if exp > 0 and now > exp
            ]
            for k in expired_keys:
                del self._store[k]
                purged += 1
        return purged

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._store)

    def keys(self) -> list[str]:
        with self._lock:
            return list(self._store.keys())

    def __contains__(self, key: str) -> bool:
        return self.get(key) is not None

    def __len__(self) -> int:
        return self.size

    def __repr__(self) -> str:
        return f"InMemoryCache(size={self.size}, max_size={self._max_size})"
