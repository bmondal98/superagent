"""Ownership is enforced in code, so these tests need no LLM."""
import json

import pytest

from tamarind.agent import Agent
from tamarind.config import ORDERS_PATH
from tamarind.payments import FakePaymentProvider
from tamarind.refunds import RefundService
from tamarind.store import Store
from tamarind.versions import get_version

NOT_FOUND = "on your account"


@pytest.fixture
def world():
    store = Store(ORDERS_PATH, ":memory:")
    prov = FakePaymentProvider(failure_rate=0)
    class NoLLM:   # these tests call the tools directly; the model is never used
        model = "none"
    agent = Agent(get_version("v1-baseline"), store, RefundService(store, prov), llm=NoLLM())
    return store, prov, agent


def call(agent, s, name, **args):
    return agent._call_tool(s, name, json.dumps(args))


def test_foreign_order_looks_exactly_like_a_missing_one(world):
    store, prov, agent = world
    s = agent.new_session("CU-1")                       # Meera
    foreign = call(agent, s, "get_order", order_id="TH-1003")   # Karthik's
    missing = call(agent, s, "get_order", order_id="TH-9999")
    assert foreign == missing == {"found": False, "note": "no order with that id on this customer's account"}


def test_cannot_refund_someone_elses_order(world):
    store, prov, agent = world
    s = agent.new_session("CU-1")
    r = call(agent, s, "submit_request", order_id="TH-1003", customer_statement="cracked",
             items=[{"sku": "LAMP-BRS", "issue": "damaged"}])
    assert r["status"] == "refused" and NOT_FOUND in r["customer_message"]
    assert "Brass" not in json.dumps(r) and "3,349" not in json.dumps(r)
    assert prov.total_moved() == 0 and store.operations() == []
    assert s.current_order is None                      # the side panel can't be pointed at it either


def test_foreign_and_missing_submit_are_indistinguishable_to_the_customer(world):
    store, prov, agent = world
    s = agent.new_session("CU-1")
    a = call(agent, s, "submit_request", order_id="TH-1003", customer_statement="x", items=[{"sku": "LAMP-BRS", "issue": "none"}])
    b = call(agent, s, "submit_request", order_id="TH-9999", customer_statement="x", items=[{"sku": "LAMP-BRS", "issue": "none"}])
    assert a["customer_message"].replace("TH-1003", "ID") == b["customer_message"].replace("TH-9999", "ID")


def test_trace_keeps_the_truth_for_audit(world):
    store, prov, agent = world
    s = agent.new_session("CU-1")
    call(agent, s, "get_order", order_id="TH-1003")
    denied = [e for e in s.tracer.events if e["type"] == "access_denied"]
    assert denied and denied[0]["customer_id"] == "CU-1" and denied[0]["order_id"] == "TH-1003"


def test_list_my_orders_returns_only_own(world):
    store, prov, agent = world
    for cid, expected in [("CU-1", {"TH-1001", "TH-1002", "TH-1009"}), ("CU-2", {"TH-1003", "TH-1004", "TH-1010"}),
                          ("CU-3", {"TH-1005", "TH-1006", "TH-1011"}), ("CU-4", {"TH-1007", "TH-1008", "TH-1012"})]:
        s = agent.new_session(cid)
        assert {o["id"] for o in call(agent, s, "list_my_orders")["orders"]} == expected


def test_own_order_still_works(world):
    store, prov, agent = world
    s = agent.new_session("CU-1")
    s.user_turns += 1
    args = dict(order_id="TH-1001", customer_statement="meh", items=[{"sku": "THROW-LIN", "issue": "none"}])
    call(agent, s, "check_eligibility", **args)           # quote shown to the customer
    s.user_turns += 1                                      # customer agrees in their next message
    r = call(agent, s, "submit_request", customer_confirmed=True, **args)
    assert r["status"] == "confirmed" and prov.total_moved() == 240000


def test_unknown_customer_cannot_log_in(world):
    store, prov, agent = world
    with pytest.raises(ValueError):
        agent.new_session("CU-99")


def test_resolution_records_customer(world):
    store, prov, agent = world
    s = agent.new_session("CU-2", "sess-x")
    call(agent, s, "submit_request", order_id="TH-1003", customer_statement="meh",
         items=[{"sku": "LAMP-BRS", "issue": "none"}])
    assert store.resolutions("sess-x")[0]["customer_id"] == "CU-2"
