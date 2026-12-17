"""Turn per-frame violations into debounced, de-duplicated alerts.

A single noisy frame must not page a supervisor, and a worker standing without
a hard hat for ten minutes must not produce 9,000 alerts. For every
(worker, violation) pair we track when it was first and last seen:

* it fires once it has persisted for ``persistence_seconds`` (gaps shorter
  than ``gap_tolerance_seconds`` don't reset the timer), then
* it won't fire again for that pair until ``cooldown_seconds`` have passed.

Untracked subjects (single images) can't be followed over time, so
``immediate=True`` fires on the first observation.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

from ppe_guard.compliance import Subject


@dataclass
class _ViolationState:
    first_seen: float
    last_seen: float
    last_alert: float | None = None


@dataclass
class AlertDecision:
    subject: Subject
    new_violations: list[str]


class AlertManager:
    def __init__(
        self,
        persistence_seconds: float = 1.5,
        gap_tolerance_seconds: float = 1.0,
        cooldown_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        state_ttl_seconds: float = 600.0,
    ):
        self.persistence = persistence_seconds
        self.gap = gap_tolerance_seconds
        self.cooldown = cooldown_seconds
        self.clock = clock
        self.state_ttl = max(state_ttl_seconds, cooldown_seconds + gap_tolerance_seconds)
        self._state: dict[tuple[str, str], _ViolationState] = {}

    def reset(self) -> None:
        self._state.clear()

    def update(self, subjects: list[Subject], immediate: bool = False) -> list[AlertDecision]:
        now = self.clock()
        decisions: list[AlertDecision] = []
        for subj in subjects:
            fired: list[str] = []
            for item in subj.violations:
                key = (subj.subject_id, item)
                st = self._state.get(key)
                if st is None or now - st.last_seen > self.gap:
                    # New episode; keep last_alert so cooldown survives brief occlusions.
                    st = _ViolationState(first_seen=now, last_seen=now, last_alert=st.last_alert if st else None)
                    self._state[key] = st
                st.last_seen = now
                persisted = immediate or (now - st.first_seen) >= self.persistence
                cooled = st.last_alert is None or (now - st.last_alert) >= self.cooldown
                if persisted and cooled:
                    st.last_alert = now
                    fired.append(item)
            if fired:
                decisions.append(AlertDecision(subj, fired))
        self._gc(now)
        return decisions

    def _gc(self, now: float) -> None:
        stale = [k for k, s in self._state.items() if now - s.last_seen > self.state_ttl]
        for k in stale:
            del self._state[k]


class RateLimiter:
    """Sliding-window limiter for outbound notifications (thread-safe enough for our use)."""

    def __init__(self, max_events: int, window_seconds: float = 60.0, clock: Callable[[], float] = time.monotonic):
        self.max_events = max_events
        self.window = window_seconds
        self.clock = clock
        self._events: deque[float] = deque()

    def allow(self) -> bool:
        now = self.clock()
        while self._events and now - self._events[0] > self.window:
            self._events.popleft()
        if len(self._events) >= self.max_events:
            return False
        self._events.append(now)
        return True
