"""Coordinate pausing/resuming requests when AI is uncertain."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field


@dataclass
class PendingDecision:
    record_id: int
    event: threading.Event = field(default_factory=threading.Event)
    action: str = "timeout"  # "confirm" | "skip" | "timeout"
    answer: str = ""


class InterventionManager:
    """Thread-safe wait/notify registry for human intervention."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: dict[int, PendingDecision] = {}

    def register(self, record_id: int) -> PendingDecision:
        with self._lock:
            decision = PendingDecision(record_id=record_id)
            self._pending[record_id] = decision
            return decision

    def wait(self, record_id: int, timeout: float) -> PendingDecision:
        with self._lock:
            decision = self._pending.get(record_id)
        if decision is None:
            return PendingDecision(record_id=record_id, action="skip")
        signaled = decision.event.wait(timeout=timeout)
        with self._lock:
            self._pending.pop(record_id, None)
        if not signaled:
            decision.action = "timeout"
        return decision

    def resolve(self, record_id: int, *, action: str, answer: str = "") -> bool:
        with self._lock:
            decision = self._pending.get(record_id)
            if decision is None:
                return False
            decision.action = action
            decision.answer = answer
            decision.event.set()
            return True

    def list_pending_ids(self) -> list[int]:
        with self._lock:
            return list(self._pending.keys())
