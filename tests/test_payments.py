"""Chaos soak: refund service vs a provider that fails ~1 call in 5. No LLM involved."""
from decimal import Decimal as Dm

import pytest

from tamarind.config import ORDERS_PATH
from tamarind.payments import FakePaymentProvider
from tamarind.refunds import RefundService
from tamarind.store import Store, make_key


def _soak(seed, honors, n=300, rate=0.2):
    store = Store(ORDERS_PATH, ":memory:")
    prov = FakePaymentProvider(failure_rate=rate, seed=seed, honors_idempotency=honors)
    svc = RefundService(store, prov)
    keys = []
    for i in range(n):
        out = svc.execute(f"SYN-{i}", "refund", ["X"], Dm("100"))
        keys.append(out.key)
        if i % 7 == 0:   # a duplicate request for the same refund must not pay twice
            svc.execute(f"SYN-{i}", "refund", ["X"], Dm("100"))
    for _ in range(20):  # reconcile until stable
        svc.reconcile()
    return store, prov, keys


@pytest.mark.parametrize("rate", [0.2, 0.5])   # 0.5 reaches the rare failed / unknown paths
@pytest.mark.parametrize("honors", [True, False])
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_never_double_paid_and_ledger_matches_provider(seed, honors, rate):
    store, prov, keys = _soak(seed, honors, rate=rate)
    for k in keys:
        op = store.get_operation(k)
        moved = prov.moved_for(k)
        assert moved in (0, 10000), f"{k} paid {moved} paise"       # at most once
        if op["status"] == "succeeded":
            assert moved == 10000, "ledger says refunded but no money moved"
        elif op["status"] == "failed":
            assert moved == 0, "ledger says failed but money moved (customer would be wrongly told no refund)"
        else:
            pytest.fail(f"{k} left in {op['status']} after reconcile")


def test_timeout_after_money_moved_is_recognised():
    store = Store(ORDERS_PATH, ":memory:")
    prov = FakePaymentProvider(failure_rate=0)
    prov.script(["timeout_after"])
    out = RefundService(store, prov).execute("TH-1001", "refund", ["THROW-LIN"], Dm("2400"))
    assert out.status == "succeeded" and len(prov.events) == 1


def test_unknown_stays_claimed_then_reconciles():
    store = Store(ORDERS_PATH, ":memory:")
    prov = FakePaymentProvider(failure_rate=0)
    prov.script(["timeout_after"])
    prov.script_lookup(["error"] * 3)
    svc = RefundService(store, prov)
    out = svc.execute("TH-1001", "refund", ["THROW-LIN"], Dm("2400"))
    assert out.status == "unknown"
    assert store.blocked_items("TH-1001")["THROW-LIN"] == "in_progress"   # cannot be refunded again
    assert svc.execute("TH-1001", "refund", ["THROW-LIN"], Dm("2400")).status == "existing"
    assert len(prov.events) == 1
    assert svc.reconcile() == [(out.key, "succeeded")]


def test_hard_failure_pays_nothing_and_frees_items():
    store = Store(ORDERS_PATH, ":memory:")
    prov = FakePaymentProvider(failure_rate=0)
    prov.script(["fail_before"] * 3)
    svc = RefundService(store, prov)
    assert svc.execute("TH-1001", "refund", ["THROW-LIN"], Dm("2400")).status == "failed"
    assert prov.total_moved() == 0
    assert "THROW-LIN" not in store.blocked_items("TH-1001")
    assert svc.execute("TH-1001", "refund", ["THROW-LIN"], Dm("2400")).status == "succeeded"
