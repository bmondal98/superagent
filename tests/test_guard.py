import pytest

from tamarind.agent import claims_refund


@pytest.mark.parametrize("text", [
    "Your refund of ₹2,400 has been refunded to you.",
    "Good news, the order has been cancelled.",
    "I've refunded the full amount.",
    "We have processed your refund.",
    "It was successfully refunded.",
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
])
def test_ignores_non_claims(text):
    assert not claims_refund(text)
