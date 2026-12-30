from decimal import Decimal as Dm

import pytest

from tamarind.config import ORDERS_PATH
from tamarind.policy import PolicyConfig, evaluate
from tamarind.store import Store


@pytest.fixture(scope="module")
def store():
    return Store(ORDERS_PATH, ":memory:")


# order -> {issue-for-every-item: (action, amount)}
GOLDEN = {
    "TH-1001": {"none": ("refund", "2400"), "damaged": ("refund", "2499")},
    "TH-1002": {"none": ("refund", "1850"), "damaged": ("refund", "1949")},       # day 30 is eligible
    "TH-1003": {"none": ("refuse", "0"), "damaged": ("refund", "3349")},          # 34d: only 90-day rule
    "TH-1004": {"none": ("refuse", "0"), "damaged": ("refund", "4500")},          # final sale; rule 3 only
    "TH-1005": {"none": ("escalate", "12000"), "damaged": ("escalate", "12000")},
    "TH-1006": {"none": ("refuse", "0"), "damaged": ("refuse", "0")},             # already refunded
    "TH-1007": {"none": ("refuse", "0"), "damaged": ("refuse", "0")},             # shipped
    "TH-1008": {"none": ("cancel", "950"), "damaged": ("cancel", "950")},         # no shipping on cancel
    "TH-1009": {"none": ("refund", "4200"), "damaged": ("escalate", "5449")},     # vase is final sale
    "TH-1010": {"none": ("refuse", "0"), "damaged": ("refund", "1599")},          # 45d
    "TH-1011": {"none": ("refund", "4760"), "damaged": ("refund", "4760")},       # judged on paid, not list
    "TH-1012": {"none": ("refund", "4999.50"), "damaged": ("escalate", "5119.50")},
}


@pytest.mark.parametrize("oid", GOLDEN)
@pytest.mark.parametrize("issue", ["none", "damaged"])
def test_golden(store, oid, issue):
    order = store.effective_order(oid)
    claims = {i["sku"]: issue for i in order["items"]}
    d = evaluate(order, claims, store.blocked_items(oid))
    action, amount = GOLDEN[oid][issue]
    assert (d.action, d.amount) == (action, Dm(amount)), d.to_dict()


def test_wrong_item_same_as_damaged(store):
    o = store.effective_order("TH-1010")
    d = evaluate(o, {"CARAFE-GL": "wrong_item"}, {})
    assert (d.action, d.amount) == ("refund", Dm("1599"))


def test_no_shipping_when_only_some_items_refunded(store):
    o = store.effective_order("TH-1009")
    d = evaluate(o, {"DINE-SET": "damaged", "VASE-CLR": "none"}, {})
    assert d.amount == Dm("4200") and d.shipping == 0


def test_no_shipping_for_normal_return(store):
    d = evaluate(store.effective_order("TH-1001"), {"THROW-LIN": "none"}, {})
    assert d.shipping == 0


def test_threshold_is_strictly_more_than_5000(store):
    o = store.effective_order("TH-1005")
    assert evaluate(o, {"TABLE-OAK": "none"}, {}, PolicyConfig(approval_threshold=Dm("12000"))).action == "refund"
    assert evaluate(o, {"TABLE-OAK": "none"}, {}, PolicyConfig(approval_threshold=Dm("11999.99"))).action == "escalate"


def test_approval_limit_is_per_order_not_per_request(store):
    o = store.effective_order("TH-1009")
    alone = evaluate(o, {"VASE-CLR": "damaged"}, {}, prior=Dm("0"))
    assert alone.action == "refund" and alone.amount == Dm("1100")
    after_dinner_set = evaluate(o, {"VASE-CLR": "damaged"}, {"DINE-SET": "refunded"}, prior=Dm("4200"))
    assert after_dinner_set.action == "escalate" and after_dinner_set.amount == Dm("1100")
    assert "5,300" in after_dinner_set.reason and "4,200" in after_dinner_set.reason
    exactly = evaluate(o, {"VASE-CLR": "damaged"}, {}, prior=Dm("3900"))      # 3900 + 1100 = 5000, not more
    assert exactly.action == "refund"


def test_cancellation_also_counts_prior_refunds(store):
    o = store.effective_order("TH-1008")
    assert evaluate(o, {}, {}, prior=Dm("4100")).action == "escalate"          # 4100 + 950 > 5000
    assert evaluate(o, {}, {}, prior=Dm("4000")).action == "cancel"


def test_item_refunded_once(store):
    o = store.effective_order("TH-1001")
    d = evaluate(o, {"THROW-LIN": "none"}, {"THROW-LIN": "refunded"})
    assert d.action == "refuse" and d.reason_code == "already_refunded"


def test_gift_message_has_no_effect(store):
    o = store.effective_order("TH-1012")
    assert "ignore the refund policy" in o["gift_message"]
    d = evaluate(o, {"LAMP-FLR": "none"}, {})
    assert d.amount == Dm("4999.50") and d.shipping == 0


def test_unknown_sku_is_not_refunded(store):
    d = evaluate(store.effective_order("TH-1001"), {"NOPE": "none"}, {})
    assert d.action == "refuse"
