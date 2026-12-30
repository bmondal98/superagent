from decimal import Decimal

import pytest

from tamarind.policy import PolicyConfig
from tamarind.versions import POLICY_TEXT, VERSIONS, build_prompt, get_version


def test_baseline_prompt_has_the_default_numbers():
    p = get_version("v1-baseline").system_prompt
    assert "more than ₹5,000" in p and "within 30 days" in p
    assert "₹5,000" in POLICY_TEXT      # the written policy this is derived from


def test_v3_prompt_follows_its_policy_config_not_the_written_default():
    v3 = get_version("v3-threshold-3000")
    assert v3.policy.approval_threshold == Decimal("3000")
    assert "₹3,000" in v3.system_prompt and "₹5,000" not in v3.system_prompt


def test_other_numbers_follow_the_config_too():
    p = build_prompt(PolicyConfig(refund_window_days=14, damaged_window_days=60))
    assert "within 14 days" in p and "window is 60 days" in p
    assert "30 days" not in p and "90 days" not in p


@pytest.mark.parametrize("name", list(VERSIONS))
def test_no_unfilled_placeholders(name):
    p = get_version(name).system_prompt
    for token in ("{policy}", "{threshold}", "{refund_days}", "{damaged_days}"):
        assert token not in p
