"""In-process cost guards: a per-client rate limit and a global daily question cap."""

import time
from collections import deque
from datetime import UTC, date, datetime

from fastapi import Request


def _utc_today() -> date:
    return datetime.now(UTC).date()


class RateLimiter:
    def __init__(self, per_minute: int, clock=time.monotonic):
        self.per_minute = per_minute
        self.clock = clock
        self.seen: dict[str, deque[float]] = {}

    def allow(self, key: str) -> bool:
        now = self.clock()
        if len(self.seen) > 10_000:  # forget idle clients
            self.seen = {k: q for k, q in self.seen.items() if q and now - q[-1] < 60}
        q = self.seen.setdefault(key, deque())
        while q and now - q[0] >= 60:
            q.popleft()
        if len(q) >= self.per_minute:
            return False
        q.append(now)
        return True


class DailyCap:
    def __init__(self, cap: int, today=_utc_today):
        self.cap = cap
        self.today = today
        self.day = today()
        self._count = 0

    def _roll(self) -> None:
        if self.today() != self.day:
            self.day, self._count = self.today(), 0

    @property
    def count(self) -> int:
        self._roll()
        return self._count

    def take(self) -> bool:
        self._roll()
        if self._count >= self.cap:
            return False
        self._count += 1
        return True


def client_ip(request: Request) -> str:
    # Caddy appends the real peer to X-Forwarded-For; the app is reachable only through Caddy.
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"
