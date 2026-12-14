"""Almacén en memoria con expiración para estado por sesión.

Evita guardar reportes y auditorías completas dentro de la cookie firmada de
Flask (límite de ~4 KB). Cada sesión se identifica con un token aleatorio y el
almacén acota el número de entradas y su tiempo de vida.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class _Entry:
    data: dict[str, Any] = field(default_factory=dict)
    updated: float = 0.0


@dataclass
class SessionStateStore:
    """Estado por sesión con TTL y límite de entradas."""

    max_entries: int = 1_000
    ttl_seconds: float = 3_600.0
    clock: Callable[[], float] = time.monotonic
    _entries: OrderedDict[str, _Entry] = field(default_factory=OrderedDict, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def _prune(self, now: float) -> None:
        expired = [
            key for key, entry in self._entries.items() if now - entry.updated > self.ttl_seconds
        ]
        for key in expired:
            self._entries.pop(key, None)

    def get(self, sid: str) -> dict[str, Any]:
        if not sid:
            return {}
        with self._lock:
            now = self.clock()
            self._prune(now)
            entry = self._entries.get(sid)
            if entry is None:
                return {}
            entry.updated = now
            self._entries.move_to_end(sid)
            return dict(entry.data)

    def set(self, sid: str, key: str, value: Any) -> None:
        if not sid:
            return
        with self._lock:
            now = self.clock()
            self._prune(now)
            entry = self._entries.get(sid)
            if entry is None:
                entry = _Entry(updated=now)
                self._entries[sid] = entry
            entry.data[key] = value
            entry.updated = now
            self._entries.move_to_end(sid)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def clear(self, sid: str) -> None:
        if not sid:
            return
        with self._lock:
            self._entries.pop(sid, None)

    def __len__(self) -> int:
        with self._lock:
            self._prune(self.clock())
            return len(self._entries)
