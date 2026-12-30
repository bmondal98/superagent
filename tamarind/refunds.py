"""Refund execution that survives a flaky provider.

Order of operations (the important part):
  1. Write intent + claim the items in the ledger BEFORE calling the provider.
  2. Call the provider with a deterministic idempotency key.
  3. On a definite failure: retry. On a timeout the outcome is unknown, so ask the provider
     (lookup by key) before deciding anything; never blindly retry a timeout.
  4. If we still can't tell, mark the operation `unknown` and keep the items claimed, so a
     second refund is impossible. `reconcile()` resolves unknowns later.
Only `succeeded` may ever be reported to the customer as "refunded".
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Callable

from .payments import FakePaymentProvider, ProviderError, ProviderTimeout
from .store import Store, make_key, paise

MAX_ATTEMPTS = 3
LOOKUP_TRIES = 3


@dataclass
class Outcome:
    status: str          # succeeded | failed | unknown | pending_approval | existing | conflict
    key: str = ""
    attempts: int = 0
    provider_ref: str | None = None
    prior_status: str | None = None   # when status == existing


class RefundService:
    def __init__(self, store: Store, provider: FakePaymentProvider):
        self.store, self.provider = store, provider

    def escalate(self, order_id, kind, skus, amount: Decimal, emit: Callable = lambda *a, **k: None) -> Outcome:
        key = make_key("escalate-" + kind, order_id, skus)
        state, row = self.store.begin_operation(key, order_id, kind, skus, paise(amount), "pending_approval")
        if state == "conflict":
            return Outcome("conflict", key)
        if state == "existing":
            return Outcome("existing", key, prior_status=row["status"])
        emit("ledger", op=key, status="pending_approval", amount=str(amount))
        return Outcome("pending_approval", key)

    def execute(self, order_id, kind, skus, amount: Decimal, emit: Callable = lambda *a, **k: None) -> Outcome:
        key = make_key(kind, order_id, skus)
        state, row = self.store.begin_operation(key, order_id, kind, skus, paise(amount), "initiated")
        if state == "conflict":
            return Outcome("conflict", key)
        if state == "existing":
            return Outcome("existing", key, row["attempts"], row["provider_ref"], row["status"])
        emit("ledger", op=key, status="initiated", amount=str(amount), items=skus)
        cents, attempts = paise(amount), 0
        while attempts < MAX_ATTEMPTS:
            attempts += 1
            try:
                ref = self.provider.refund(key, cents, order_id)
                self.store.update_operation(key, "succeeded", attempts, ref)
                emit("payment_attempt", op=key, attempt=attempts, result="ok", ref=ref)
                return Outcome("succeeded", key, attempts, ref)
            except ProviderError as e:
                emit("payment_attempt", op=key, attempt=attempts, result="failed_no_money_moved", error=str(e))
                continue  # definite failure: safe to retry
            except ProviderTimeout as e:
                emit("payment_attempt", op=key, attempt=attempts, result="timeout_unknown", error=str(e))
                found = self._lookup(key, emit)
                if found == "error":
                    self.store.update_operation(key, "unknown", attempts,
                                                detail="timeout and provider lookup also failed")
                    return Outcome("unknown", key, attempts)
                if found:
                    self.store.update_operation(key, "succeeded", attempts, found,
                                                detail="confirmed by lookup after timeout")
                    emit("reconciled", op=key, result="money had moved; marked succeeded", ref=found)
                    return Outcome("succeeded", key, attempts, found)
                emit("reconciled", op=key, result="lookup says nothing moved; safe to retry")
        self.store.update_operation(key, "failed", attempts, detail="provider kept failing")
        return Outcome("failed", key, attempts)

    def _lookup(self, key, emit):
        for _ in range(LOOKUP_TRIES):
            try:
                return self.provider.lookup(key)
            except ProviderTimeout:
                continue
        return "error"

    def reconcile(self, emit: Callable = lambda *a, **k: None) -> list[tuple[str, str]]:
        """Resolve operations stuck in `unknown` / `initiated`. Safe to run repeatedly."""
        results = []
        for op in self.store.operations(statuses=("unknown", "initiated")):
            found = self._lookup(op["key"], emit)
            if found == "error":
                results.append((op["key"], "still_unknown"))
            elif found:
                self.store.update_operation(op["key"], "succeeded", provider_ref=found,
                                            detail="resolved by reconcile")
                results.append((op["key"], "succeeded"))
            else:
                self.store.update_operation(op["key"], "failed", detail="reconcile: no money moved")
                results.append((op["key"], "failed"))
            emit("reconciled", op=op["key"], result=results[-1][1])
        return results
