"""Limitador de intentos fallidos de acceso, reutilizable por Flask y Streamlit.

El estado vive en memoria y expira por ventana de tiempo. No persiste entre
reinicios: es una defensa básica contra fuerza bruta, no un reemplazo de un
sistema distribuido (Redis) en producción.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass
class AttemptLimiter:
    """Cuenta intentos fallidos por clave dentro de una ventana deslizante."""

    max_attempts: int = 5
    window_seconds: float = 900.0
    max_keys: int = 10_000
    clock: Callable[[], float] = time.monotonic
    _attempts: dict[str, deque[float]] = field(default_factory=dict, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    @staticmethod
    def build_key(ip: str, username: str = "") -> str:
        """Construye una clave estable por IP y, opcionalmente, por usuario."""
        ip = (ip or "desconocida").strip()
        username = (username or "").strip().lower()
        return f"{ip}|{username}" if username else ip

    def _prune(self, key: str, now: float) -> deque[float]:
        attempts = self._attempts.get(key)
        if attempts is None:
            return deque()
        cutoff = now - self.window_seconds
        while attempts and attempts[0] <= cutoff:
            attempts.popleft()
        if not attempts:
            self._attempts.pop(key, None)
            return deque()
        return attempts

    def _prune_all(self, now: float) -> None:
        for key in list(self._attempts):
            self._prune(key, now)

    def _evict_if_needed(self, now: float) -> None:
        if len(self._attempts) <= self.max_keys:
            return
        self._prune_all(now)
        while len(self._attempts) > self.max_keys:
            oldest_key = next(iter(self._attempts))
            self._attempts.pop(oldest_key, None)

    def is_limited(self, key: str) -> bool:
        with self._lock:
            now = self.clock()
            return len(self._prune(key, now)) >= self.max_attempts

    def register_failure(self, key: str) -> None:
        with self._lock:
            now = self.clock()
            attempts = self._prune(key, now)
            attempts.append(now)
            self._attempts[key] = attempts
            self._evict_if_needed(now)

    def reset(self, key: str) -> None:
        with self._lock:
            self._attempts.pop(key, None)

    def retry_after(self, key: str) -> int:
        """Segundos que faltan para que la clave vuelva a tener intentos."""
        with self._lock:
            now = self.clock()
            attempts = self._prune(key, now)
            if len(attempts) < self.max_attempts:
                return 0
            return max(1, math.ceil(attempts[0] + self.window_seconds - now))

    def clear(self) -> None:
        with self._lock:
            self._attempts.clear()
