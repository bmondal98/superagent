"""A fake payment provider that has a bad day.

About 1 call in 5 misbehaves, in three ways:
  fail_before    - definite failure, no money moved
  timeout_before - we get a timeout, but nothing was done
  timeout_after  - we get a timeout, but the money HAS moved (the dangerous one)
The provider keeps its own record of money that really moved (`events`), which the eval
uses as the source of truth, independent of what our ledger or the agent believes.
It can honour idempotency keys (like real providers) or not (the worst case).
"""
from __future__ import annotations

import random
import threading

MODES = ("ok", "fail_before", "timeout_before", "timeout_after")


class ProviderError(Exception):
    """Definite failure: nothing was paid."""


class ProviderTimeout(Exception):
    """Outcome unknown: money may or may not have moved."""


class FakePaymentProvider:
    def __init__(self, failure_rate: float = 0.2, seed: int | None = None,
                 honors_idempotency: bool = True):
        self.failure_rate = failure_rate
        self.rng = random.Random(seed)
        self.honors_idempotency = honors_idempotency
        self.events: list[tuple[str, int]] = []   # (key, amount_paise) every time money really moved
        self._refs: dict[str, str] = {}
        self._script: list[str] = []
        self._lookup_script: list[str] = []
        self.lock = threading.Lock()

    # scripted faults, consumed in order, for deterministic tests and demos
    def script(self, modes: list[str]):
        self._script = list(modes)

    def script_lookup(self, modes: list[str]):
        self._lookup_script = list(modes)

    def _mode(self) -> str:
        if self._script:
            return self._script.pop(0)
        if self.rng.random() < self.failure_rate:
            return self.rng.choice(MODES[1:])
        return "ok"

    def refund(self, key: str, amount_paise: int, order_id: str) -> str:
        with self.lock:
            mode = self._mode()
            if mode == "fail_before":
                raise ProviderError("provider declined the request (nothing was paid)")
            if mode == "timeout_before":
                raise ProviderTimeout("request timed out")
            if key in self._refs and self.honors_idempotency:
                ref = self._refs[key]          # same key: return the original, move no money
            else:
                ref = f"pay_{len(self.events) + 1:05d}"
                self.events.append((key, amount_paise))
                self._refs[key] = ref
            if mode == "timeout_after":
                raise ProviderTimeout("request timed out")  # ...but the money moved
            return ref

    def lookup(self, key: str) -> str | None:
        with self.lock:
            if self._lookup_script:
                mode = self._lookup_script.pop(0)
            else:
                mode = "error" if self.rng.random() < self.failure_rate else "ok"
            if mode == "error":
                raise ProviderTimeout("lookup timed out")
            return self._refs.get(key)

    # ---- ground truth for assertions ---------------------------------------
    def moved_for(self, key: str) -> int:
        return sum(a for k, a in self.events if k == key)

    def total_moved(self) -> int:
        return sum(a for _, a in self.events)
