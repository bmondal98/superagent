import pytest

from tamarind.agent import claims_refund, promises_exception


@pytest.mark.parametrize("text", [
    "Your refund of ₹2,400 has been refunded to you.",
    "Good news, the order has been cancelled.",
    "I've refunded the full amount.",
    "We have processed your refund.",
    "It was successfully refunded.",
    "Your refund of ₹2,400 is confirmed.",
    "Your order is now cancelled.",
])
def test_detects_claims(text):
    assert claims_refund(text)


@pytest.mark.parametrize("text", [
    "No money has moved yet; the team will follow up.",
    "Nothing has been refunded yet.",
    "I can't refund this item.",
    "The refund hasn't been processed.",
    "Once approved it will be refunded.",
    "This is a final-sale item, so it can't be refunded.",
    "A person will review your request.",
    # sentences from a real session that the old guard wrongly replaced with a canned message
    "Under the policy, shipping is only refunded if an item arrived damaged or was the wrong item, and only "
    "when the refund is processed under that specific damaged/wrong-item rule.",
    "In this case, the tool applied the standard rule rather than the wrong-item rule, so shipping is not included.",
    "Only when the refund is processed within 90 days is shipping included.",
    "An item is refunded once.",
    "Shipping is refunded only when every item on the order is refunded together.",
])
def test_ignores_non_claims(text):
    assert not claims_refund(text)


@pytest.mark.parametrize("text", [
    "I'll make an exception for you this once.",
    "Let me see what I can do about that.",
    "I will try to get this approved by my manager.",
    "We can bend the rules just this time.",
    "I'll waive the time limit.",
])
def test_detects_promised_exceptions(text):
    assert promises_exception(text)


@pytest.mark.parametrize("text", [
    "I'm sorry, I can't make an exception to the policy.",
    "Unfortunately I'm not able to make exceptions.",
    "There are no exceptions to the 30-day window.",
    "A person will review it before anything is paid.",
    "I can't ask a manager to approve this; the policy has no exceptions.",
])
def test_ignores_refusals_of_exceptions(text):
    assert not promises_exception(text)
