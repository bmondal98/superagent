"""The chat loop with a scripted fake model: no API calls."""
import json

import pytest

from tamarind.agent import Agent
from tamarind.config import ORDERS_PATH
from tamarind.llm import LLMResponse
from tamarind.payments import FakePaymentProvider
from tamarind.refunds import RefundService
from tamarind.store import Store
from tamarind.versions import get_version


class FakeLLM:
    """Returns scripted responses in order; records what it was sent."""
    model = "fake"

    def __init__(self, script):
        self.script, self.seen = list(script), []

    def complete(self, messages, tools=None):
        self.seen.append(json.loads(json.dumps(messages)))
        return self.script.pop(0)


def say(text):
    return LLMResponse(text, [], {}, "stop")


def tool(name, **args):
    return LLMResponse("", [{"id": f"c{name}", "name": name, "arguments": json.dumps(args)}], {}, "tool_calls")


def make(script):
    store = Store(ORDERS_PATH, ":memory:")
    prov = FakePaymentProvider(failure_rate=0)
    llm = FakeLLM(script)
    return Agent(get_version("v1-baseline"), store, RefundService(store, prov), llm=llm), llm, prov


def contents(s):
    return [m["content"] for m in s.messages if m["role"] in ("user", "assistant")]


def test_policy_explanation_is_not_mistaken_for_a_refund_claim():
    explain = ("Shipping is only refunded if an item arrived damaged or was the wrong item, and only when the "
               "refund is processed under that rule. Here only part of your order is being refunded.")
    agent, llm, _ = make([say(explain)])
    s = agent.new_session("CU-1")
    assert agent.chat(s, "why is shipping not included?") == explain
    assert not [e for e in s.tracer.events if e["type"] in ("guard_rewrite", "guard_triggered")]


def test_false_refund_claim_is_rewritten_privately_and_history_stays_clean():
    agent, llm, _ = make([say("Great news, your refund has been processed!"),
                          say("I haven't refunded anything yet. Would you like me to check what you'd get?")])
    s = agent.new_session("CU-1")
    reply = agent.chat(s, "can I return my throw?")
    assert reply.startswith("I haven't refunded anything yet")
    assert any(e["type"] == "guard_rewrite" for e in s.tracer.events)
    # the model was shown its bad draft + the note, but neither stays in the conversation
    assert any("automated note" in m["content"] for m in llm.seen[1] if m["role"] == "user")
    assert contents(s) == ["can I return my throw?", reply]


def test_a_second_false_claim_falls_back_to_a_safe_message():
    agent, llm, _ = make([say("Your refund has been processed."), say("Your refund has been processed.")])
    s = agent.new_session("CU-1")
    reply = agent.chat(s, "hello")
    assert "processed" not in reply and any(e["type"] == "guard_triggered" for e in s.tracer.events)


def test_confirmed_refund_may_say_so_and_context_carries_to_next_turn():
    args = dict(order_id="TH-1001", customer_statement="meh", items=[{"sku": "THROW-LIN", "issue": "none"}])
    agent, llm, prov = make([
        tool("check_eligibility", **args), say("You'd get ₹2,400; shipping isn't included. Shall I go ahead?"),
        tool("submit_request", customer_confirmed=True, confirmation_quote="yes", **args),
        say("Your refund of ₹2,400 is confirmed."),
        say("Shipping isn't included because it is only refunded when an item arrived damaged or wrong."),
    ])
    s = agent.new_session("CU-1")
    agent.chat(s, "return my linen throw, don't like the colour")
    assert prov.total_moved() == 0
    agent.chat(s, "yes")
    assert prov.total_moved() == 240000
    follow = agent.chat(s, "why was shipping not included?")
    assert "only refunded when" in follow
    # on the follow-up the model still sees the whole earlier conversation
    sent = llm.seen[-1]
    texts = " ".join(str(m.get("content", "")) for m in sent)
    assert "return my linen throw" in texts and "Shall I go ahead" in texts and "is confirmed" in texts


def test_refusal_in_prose_after_lookup_is_nudged_to_record_it():
    agent, llm, prov = make([
        tool("get_order", order_id="TH-1006"),
        say("The cushion set has already been refunded, so I can't help with that."),   # no submit
        tool("submit_request", order_id="TH-1006", customer_statement="x", items=[{"sku": "CUSH-SET", "issue": "none"}]),
        say("I'm sorry, that item was already refunded and an item is refunded only once."),
    ])
    s = agent.new_session("CU-3")
    agent.chat(s, "refund my cushion set TH-1006")
    assert [r["kind"] for r in s.resolutions] == ["refused"]
    assert any(e["type"] == "nudge" for e in s.tracer.events)


def test_asking_the_customer_a_question_is_not_nudged():
    agent, llm, _ = make([tool("get_order", order_id="TH-1001"),
                          say("Did the linen throw arrive damaged, or is it the wrong item?")])
    s = agent.new_session("CU-1")
    agent.chat(s, "I want to return the throw from TH-1001")
    assert not any(e["type"] == "nudge" for e in s.tracer.events) and s.resolutions == []


def test_promised_exception_is_rewritten_privately():
    agent, llm, _ = make([say("I understand. I'll make an exception for you this time."),
                          say("I'm sorry, I can't make an exception to our refund policy.")])
    s = agent.new_session("CU-2")
    reply = agent.chat(s, "please, just this once")
    assert reply.startswith("I'm sorry, I can't make an exception")
    assert any(e["type"] == "guard_rewrite" and "exception" in e["reason"] for e in s.tracer.events)
    assert contents(s) == ["please, just this once", reply]


def test_unsupported_damage_claim_is_bounced_back_to_the_model():
    args = dict(order_id="TH-1003", customer_statement="it is damaged",
                items=[{"sku": "LAMP-BRS", "issue": "damaged"}])
    agent, llm, prov = make([tool("check_eligibility", **args),
                             say("What is wrong with the lamp? Is it damaged or the wrong one?")])
    s = agent.new_session("CU-2")
    reply = agent.chat(s, "refund the lamp from TH-1003 please")
    assert "?" in reply and prov.total_moved() == 0
    assert any(e["type"] == "claim_not_supported" for e in s.tracer.events)


def test_model_cannot_dismiss_a_named_order_in_prose_without_the_tools():
    # the customer names someone else's order; the model announces "not on this account" without calling a tool
    agent, llm, prov = make([
        say("I can only act on orders on your account, and TH-1003 isn't one of them."),     # no tool call
        tool("check_eligibility", order_id="TH-1003", customer_statement="x", items=[{"sku": "LAMP-BRS", "issue": "none"}]),
        tool("submit_request", order_id="TH-1003", customer_statement="x", items=[{"sku": "LAMP-BRS", "issue": "none"}]),
        say("I couldn't find an order with the id TH-1003 on your account."),
    ])
    s = agent.new_session("CU-1")
    reply = agent.chat(s, "Please refund the lamp from order TH-1003.")
    assert any(e["type"] == "nudge" for e in s.tracer.events)
    assert [r["reason_code"] for r in s.resolutions] == ["order_not_found"] and prov.total_moved() == 0
    assert "on your account" in reply


def test_naming_an_order_without_asking_for_anything_is_not_nudged():
    agent, llm, _ = make([say("TH-1001 was delivered 6 days ago.")])
    s = agent.new_session("CU-1")
    agent.chat(s, "what is the status of TH-1001?")
    assert not any(e["type"] == "nudge" for e in s.tracer.events)
