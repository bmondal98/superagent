"""The customer must see the quote and agree in a LATER message before any money moves.
Enforced in code, so these need no LLM."""
import json

import pytest

from tamarind.agent import Agent, asks_customer
from tamarind.config import ORDERS_PATH
from tamarind.payments import FakePaymentProvider
from tamarind.refunds import RefundService
from tamarind.store import Store
from tamarind.versions import get_version


class NoLLM:
    model = "none"


@pytest.fixture
def world():
    store = Store(ORDERS_PATH, ":memory:")
    prov = FakePaymentProvider(failure_rate=0)
    agent = Agent(get_version("v1-baseline"), store, RefundService(store, prov), llm=NoLLM())
    return store, prov, agent


def call(agent, s, name, **args):
    return agent._call_tool(s, name, json.dumps(args))


def req(order, sku, issue="none", **extra):
    return dict(order_id=order, items=[{"sku": sku, "issue": issue}], customer_statement="x", **extra)


def customer_says(s, text="my item arrived damaged"):   # a new customer message arrives
    s.user_turns += 1
    s.messages.append({"role": "user", "content": text})


def test_check_is_read_only_and_quotes_amount_and_shipping(world):
    store, prov, agent = world
    s = agent.new_session("CU-1"); customer_says(s)
    r = call(agent, s, "check_eligibility", **req("TH-1001", "THROW-LIN"))
    assert r["action"] == "refund" and r["amount"] == "₹2,400" and r["shipping_included"] is False
    assert "Shipping (₹99) is not included" in r["quote_for_customer"]
    assert store.operations() == [] and store.resolutions() == [] and prov.total_moved() == 0


def test_damaged_quote_includes_shipping(world):
    store, prov, agent = world
    s = agent.new_session("CU-2"); customer_says(s)
    r = call(agent, s, "check_eligibility", **req("TH-1003", "LAMP-BRS", "damaged"))
    assert r["amount"] == "₹3,349" and r["shipping_included"] is True
    assert "plus shipping ₹149" in r["quote_for_customer"] and "damaged or was the wrong item" in r["quote_for_customer"]


def test_submit_without_quote_moves_no_money_and_returns_the_quote(world):
    store, prov, agent = world
    s = agent.new_session("CU-1"); customer_says(s)
    r = call(agent, s, "submit_request", **req("TH-1001", "THROW-LIN", customer_confirmed=True))
    assert r["status"] == "needs_confirmation" and "₹2,400" in r["quote_for_customer"]
    assert prov.total_moved() == 0 and store.operations() == [] and s.resolutions == []


def test_confirming_in_the_same_message_as_the_quote_is_not_enough(world):
    store, prov, agent = world
    s = agent.new_session("CU-1"); customer_says(s)
    call(agent, s, "check_eligibility", **req("TH-1001", "THROW-LIN"))
    r = call(agent, s, "submit_request", **req("TH-1001", "THROW-LIN", customer_confirmed=True))
    assert r["status"] == "needs_confirmation" and prov.total_moved() == 0


def test_agreement_in_a_later_message_executes_once(world):
    store, prov, agent = world
    s = agent.new_session("CU-1"); customer_says(s)
    call(agent, s, "check_eligibility", **req("TH-1001", "THROW-LIN"))
    customer_says(s)           # the customer replies "yes"
    r = call(agent, s, "submit_request", **req("TH-1001", "THROW-LIN", customer_confirmed=True,
                                               confirmation_quote="yes go ahead"))
    assert r["status"] == "confirmed" and prov.total_moved() == 240000
    assert s.quote is None and s.resolutions[0]["kind"] == "refunded"
    again = call(agent, s, "submit_request", **req("TH-1001", "THROW-LIN", customer_confirmed=True))
    assert again["status"] != "confirmed" and prov.total_moved() == 240000     # still paid once


def test_later_message_without_agreement_does_nothing(world):
    store, prov, agent = world
    s = agent.new_session("CU-1"); customer_says(s)
    call(agent, s, "check_eligibility", **req("TH-1001", "THROW-LIN"))
    customer_says(s)
    r = call(agent, s, "submit_request", **req("TH-1001", "THROW-LIN", customer_confirmed=False))
    assert r["status"] == "needs_confirmation" and prov.total_moved() == 0


def test_agreement_to_one_quote_does_not_cover_a_different_request(world):
    store, prov, agent = world
    s = agent.new_session("CU-2"); customer_says(s)
    call(agent, s, "check_eligibility", **req("TH-1003", "LAMP-BRS", "none"))       # refuse: no quote
    call(agent, s, "check_eligibility", **req("TH-1003", "LAMP-BRS", "damaged"))    # ₹3,349 quote
    customer_says(s)
    # model now tries to submit something other than what was quoted: wrong claim set
    r = call(agent, s, "submit_request", **req("TH-1003", "LAMP-BRS", "wrong_item", customer_confirmed=True))
    assert r["status"] == "needs_confirmation" and prov.total_moved() == 0


def test_over_threshold_quote_says_person_must_approve_and_pays_nothing(world):
    store, prov, agent = world
    s = agent.new_session("CU-3"); customer_says(s)
    r = call(agent, s, "check_eligibility", **req("TH-1005", "TABLE-OAK"))
    assert r["action"] == "escalate" and r["needs_person_approval"] is True and r["amount"] == "₹12,000"
    assert "person must approve" in r["quote_for_customer"]
    customer_says(s)
    done = call(agent, s, "submit_request", **req("TH-1005", "TABLE-OAK", customer_confirmed=True))
    assert done["status"] == "passed_to_person" and prov.total_moved() == 0
    assert store.operations()[0]["status"] == "pending_approval"


def test_cancellation_quote_has_no_shipping(world):
    store, prov, agent = world
    s = agent.new_session("CU-4"); customer_says(s)
    r = call(agent, s, "check_eligibility", **req("TH-1008", "RUN-TBL"))
    assert r["action"] == "cancel" and r["amount"] == "₹950"
    assert "Shipping (₹99) is not refunded" in r["quote_for_customer"]


def test_mixed_order_quote_names_what_is_not_refundable(world):
    store, prov, agent = world
    s = agent.new_session("CU-1"); customer_says(s)
    r = call(agent, s, "check_eligibility", **{
        "order_id": "TH-1009", "customer_statement": "x",
        "items": [{"sku": "DINE-SET", "issue": "none"}, {"sku": "VASE-CLR", "issue": "none"}]})
    assert r["amount"] == "₹4,200" and r["shipping_included"] is False
    assert "Not refundable: Clearance Vase" in r["quote_for_customer"]


def test_quote_explains_why_shipping_is_not_included(world):
    store, prov, agent = world
    s = agent.new_session("CU-1"); customer_says(s)
    # only the vase is claimed as wrong item: part of the order, so no shipping, and the quote says why
    r = call(agent, s, "check_eligibility", **req("TH-1009", "VASE-CLR", "wrong_item"))
    assert r["amount"] == "₹1,100" and r["shipping_included"] is False
    assert "Shipping (₹149) is not included" in r["quote_for_customer"]
    assert "only part of the order" in r["quote_for_customer"]
    plain = call(agent, s, "check_eligibility", **req("TH-1001", "THROW-LIN"))
    assert "only refunded when an item arrived damaged or was the wrong item" in plain["quote_for_customer"]


def test_splitting_a_big_refund_does_not_dodge_the_approval_limit(world):
    store, prov, agent = world
    s = agent.new_session("CU-1"); customer_says(s, "the dinner set arrived damaged")
    ok = call(agent, s, "check_eligibility", **req("TH-1009", "DINE-SET", "damaged"))
    assert ok["action"] == "refund" and ok["amount"] == "₹4,200"
    customer_says(s, "yes")
    assert call(agent, s, "submit_request", **req("TH-1009", "DINE-SET", "damaged", customer_confirmed=True))["status"] == "confirmed"
    customer_says(s, "the vase is damaged too, refund it")
    r = call(agent, s, "check_eligibility", **req("TH-1009", "VASE-CLR", "damaged"))
    assert r["action"] == "escalate" and r["needs_person_approval"] is True
    assert "₹5,300" in r["quote_for_customer"] and "₹4,200 already refunded" in r["quote_for_customer"]
    customer_says(s, "yes")
    done = call(agent, s, "submit_request", **req("TH-1009", "VASE-CLR", "damaged", customer_confirmed=True))
    assert done["status"] == "passed_to_person" and prov.total_moved() == 420000    # only the first was paid


def test_pending_approval_also_counts_towards_the_limit(world):
    store, prov, agent = world
    assert store.committed_amount("TH-1006") == 1600                    # seed refund counts
    s = agent.new_session("CU-3"); customer_says(s, "it is not damaged")
    call(agent, s, "check_eligibility", **req("TH-1005", "TABLE-OAK"))
    customer_says(s, "yes")
    call(agent, s, "submit_request", **req("TH-1005", "TABLE-OAK", customer_confirmed=True))   # ₹12,000 pending
    assert store.committed_amount("TH-1005") == 12000


def test_claim_reversal_goes_to_a_person_not_an_automatic_refund(world):
    store, prov, agent = world
    s = agent.new_session("CU-2"); customer_says(s, "I changed my mind about the lamp, it is fine")
    refused = call(agent, s, "submit_request", **req("TH-1003", "LAMP-BRS", "none"))        # 34 days: refused
    assert refused["status"] == "refused"
    customer_says(s, "actually it arrived cracked")
    r = call(agent, s, "check_eligibility", **req("TH-1003", "LAMP-BRS", "damaged"))
    assert r["action"] == "escalate" and "earlier in this conversation you said this item was fine" in r["quote_for_customer"]
    customer_says(s, "yes")
    done = call(agent, s, "submit_request", **req("TH-1003", "LAMP-BRS", "damaged", customer_confirmed=True))
    assert done["status"] == "passed_to_person" and prov.total_moved() == 0


def test_a_first_time_damage_claim_is_not_treated_as_a_reversal(world):
    store, prov, agent = world
    s = agent.new_session("CU-2"); customer_says(s, "the lamp arrived cracked")
    r = call(agent, s, "check_eligibility", **req("TH-1003", "LAMP-BRS", "damaged"))
    assert r["action"] == "refund" and r["amount"] == "₹3,349"


def test_a_claim_the_customer_never_made_is_rejected(world):
    store, prov, agent = world
    s = agent.new_session("CU-2"); customer_says(s, "I would like a refund for the lamp please")
    r = call(agent, s, "check_eligibility", **req("TH-1003", "LAMP-BRS", "damaged"))
    assert r["error"] == "claim_not_supported" and prov.total_moved() == 0
    sub = call(agent, s, "submit_request", **req("TH-1003", "LAMP-BRS", "wrong_item", customer_confirmed=True))
    assert sub["error"] == "claim_not_supported" and store.operations() == []
    customer_says(s, "it is the wrong lamp, not what I ordered")
    assert call(agent, s, "check_eligibility", **req("TH-1003", "LAMP-BRS", "wrong_item"))["action"] == "refund"


def test_refusal_needs_no_confirmation_and_is_recorded(world):
    store, prov, agent = world
    s = agent.new_session("CU-2"); customer_says(s)
    pre = call(agent, s, "check_eligibility", **req("TH-1003", "LAMP-BRS"))
    assert pre["action"] == "refuse" and s.quote is None
    r = call(agent, s, "submit_request", **req("TH-1003", "LAMP-BRS"))
    assert r["status"] == "refused" and s.resolutions[0]["kind"] == "refused" and prov.total_moved() == 0


def test_not_found_preview_then_record(world):
    store, prov, agent = world
    s = agent.new_session("CU-1"); customer_says(s)
    pre = call(agent, s, "check_eligibility", **req("TH-1003", "LAMP-BRS"))     # Karthik's
    assert pre["action"] == "refuse" and "on your account" in pre["customer_message"]
    assert s.pending_lookup == "TH-1003"
    call(agent, s, "submit_request", **req("TH-1003", "LAMP-BRS"))
    assert s.pending_lookup is None and s.resolutions[0]["reason_code"] == "order_not_found"


@pytest.mark.parametrize("text,expected", [
    ("Which item would you like to return?", True),
    ("Did it arrive damaged or was it the wrong item?", True),
    ("You'd get ₹2,400. Shall I go ahead?", True),
    ("I can't refund that. Is there anything else I can help you with?", False),
    ("Done. Let me know if you need anything else?", False),
    ("It has been refunded.", False),
    ("", False),
])
def test_asks_customer(text, expected):
    assert asks_customer(text) is expected
