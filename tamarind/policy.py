"""Deterministic refund policy engine.

The policy lives here, as code, with rule ids R1..R7 matching refund-policy.md.
The LLM never computes an outcome or an amount: it only passes in what the customer
claims (per item: none / damaged / wrong_item) and relays the Decision this returns.
All money is Decimal.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Optional

ISSUES = ("none", "damaged", "wrong_item")
SHIPPING = "SHIPPING"  # pseudo-sku so shipping is also refunded at most once


def D(x) -> Decimal:
    return x if isinstance(x, Decimal) else Decimal(str(x))


def inr(x: Decimal) -> str:
    x = D(x)
    return f"₹{int(x):,}" if x == x.to_integral_value() else f"₹{x:,.2f}"


@dataclass(frozen=True)
class PolicyConfig:
    refund_window_days: int = 30       # R1
    damaged_window_days: int = 90      # R3
    approval_threshold: Decimal = Decimal("5000")  # R6: strictly more than this needs a person


@dataclass
class ItemDecision:
    sku: str
    name: str
    eligible: bool
    amount: Decimal
    rule: str
    reason_code: str
    reason: str


@dataclass
class Decision:
    order_id: str
    action: str                 # refund | cancel | escalate | refuse
    kind: str                   # refund | cancel  (what escalate/refund would do)
    amount: Decimal             # total money out, items + shipping
    shipping: Decimal
    items: list[ItemDecision] = field(default_factory=list)
    rules: list[str] = field(default_factory=list)
    reason_code: str = ""
    reason: str = ""
    prior: Decimal = Decimal(0)     # already refunded / pending on this order before this request

    @property
    def skus(self) -> list[str]:
        out = [i.sku for i in self.items if i.eligible]
        if self.shipping > 0:
            out.append(SHIPPING)
        return out

    def to_dict(self) -> dict:
        return {
            "order_id": self.order_id, "action": self.action, "kind": self.kind,
            "amount": str(self.amount), "shipping": str(self.shipping), "prior_on_order": str(self.prior),
            "rules": self.rules, "reason_code": self.reason_code, "reason": self.reason,
            "items": [{"sku": i.sku, "eligible": i.eligible, "amount": str(i.amount),
                       "rule": i.rule, "reason_code": i.reason_code, "reason": i.reason}
                      for i in self.items],
        }


def _refuse(order_id, code, reason, rules, items=None) -> Decision:
    return Decision(order_id, "refuse", "refund", Decimal(0), Decimal(0),
                    items or [], rules, code, reason)


def _needs_approval(prior: Decimal, amount: Decimal, cfg: PolicyConfig) -> bool:
    """R6 is per ORDER: what was already refunded or is pending on the order counts towards the limit,
    so splitting one big refund into several small requests doesn't get around the approval."""
    return prior + amount > cfg.approval_threshold


def _approval_reason(prior: Decimal, amount: Decimal, cfg: PolicyConfig, what: str) -> str:
    if prior > 0:
        return (f"Refunds on this order would total {inr(prior + amount)} ({inr(prior)} already refunded or "
                f"pending plus {inr(amount)} now), which is more than {inr(cfg.approval_threshold)}, so a person "
                f"must approve it.")
    return f"{what} of {inr(amount)} is more than {inr(cfg.approval_threshold)}, so a person must approve it."


def evaluate(order: dict, claims: dict[str, str], blocked: dict[str, str],
             cfg: PolicyConfig = PolicyConfig(), *, prior: Decimal = Decimal(0)) -> Decision:
    """order: effective order. claims: sku -> issue. blocked: sku -> reason it can't be refunded again.
    prior: money already refunded or pending on this order (counts towards the R6 approval limit)."""
    oid, status = order["id"], order["status"]
    all_items = order["items"]
    if not claims:
        claims = {i["sku"]: "none" for i in all_items}

    if status == "cancelled":
        return _refuse(oid, "order_cancelled", "This order has already been cancelled.", ["R5"])

    if status == "shipped":
        return _refuse(oid, "shipped_not_delivered",
                       "The order has shipped but not been delivered, so it can't be refunded yet, "
                       "and it is too late to cancel it.", ["R5"])

    if status == "processing":
        if any(i["sku"] in blocked for i in all_items):
            return _refuse(oid, "already_in_progress",
                           "A cancellation for this order is already in progress.", ["R7"])
        amount = sum((D(i["paid"]) for i in all_items), Decimal(0))  # paid amount only, no shipping
        items = [ItemDecision(i["sku"], i["name"], True, D(i["paid"]), "R5", "cancellable",
                              "Not shipped yet, so it can be cancelled") for i in all_items]
        d = Decision(oid, "cancel", "cancel", amount, Decimal(0), items, ["R5"], "cancellable",
                     "Order has not shipped, so it is cancelled and the paid amount is returned (shipping is not).")
        d.prior = prior
        if _needs_approval(prior, amount, cfg):
            d.action, d.reason_code = "escalate", "needs_approval"
            d.rules.append("R6")
            d.reason = _approval_reason(prior, amount, cfg, "Cancellation refund")
        return d

    # delivered
    days = order["delivered_days_ago"]
    by_sku = {i["sku"]: i for i in all_items}
    decisions: list[ItemDecision] = []
    for sku, issue in claims.items():
        item = by_sku.get(sku)
        if item is None:
            decisions.append(ItemDecision(sku, sku, False, Decimal(0), "-", "not_in_order",
                                          f"{sku} is not part of this order."))
            continue
        name, paid = item["name"], D(item["paid"])
        has_issue = issue in ("damaged", "wrong_item")
        rule = "R3" if has_issue else "R1"
        if sku in blocked:
            why = {"pending_approval": "A refund for this item is already waiting for approval.",
                   "in_progress": "A refund for this item is already being processed."}.get(
                blocked[sku], "This item has already been refunded, and an item is refunded only once.")
            decisions.append(ItemDecision(sku, name, False, Decimal(0), "R7", "already_refunded", why))
        elif item["final_sale"] and not has_issue:
            decisions.append(ItemDecision(sku, name, False, Decimal(0), "R4", "final_sale",
                                          "This is a final-sale item, which isn't refundable."))
        else:
            window = cfg.damaged_window_days if has_issue else cfg.refund_window_days
            if days > window:
                decisions.append(ItemDecision(
                    sku, name, False, Decimal(0), rule, "outside_window",
                    f"Delivered {days} days ago, which is outside the {window}-day window"
                    + (" for damaged or wrong items." if has_issue else ".")))
            else:
                decisions.append(ItemDecision(sku, name, True, paid, rule, "eligible",
                                              "Eligible" + (" (damaged / wrong item)" if has_issue else "")))

    eligible = [d for d in decisions if d.eligible]
    if not eligible:
        first = decisions[0]
        return _refuse(oid, first.reason_code, " ".join(d.reason for d in decisions),
                       sorted({d.rule for d in decisions}), decisions)

    items_total = sum((d.amount for d in eligible), Decimal(0))
    # Shipping is refunded only if the order arrived damaged/wrong AND every item on the
    # order is being refunded in this request (never when some items are refused/unrequested).
    refunded_skus = {d.sku for d in eligible}
    all_covered = refunded_skus == set(by_sku)
    any_issue = any(claims[d.sku] in ("damaged", "wrong_item") for d in eligible)
    shipping = D(order["shipping_paid"]) if (all_covered and any_issue) else Decimal(0)

    total = items_total + shipping
    rules = sorted({d.rule for d in decisions} | ({"R3"} if shipping > 0 else set()) | {"R2"})
    skipped = [d for d in decisions if not d.eligible]
    note = " ".join(f"{d.name}: {d.reason}" for d in skipped)
    d = Decision(oid, "refund", "refund", total, shipping, decisions, rules, "eligible", note)
    d.prior = prior
    if _needs_approval(prior, total, cfg):
        d.action, d.reason_code = "escalate", "needs_approval"
        d.rules = sorted(set(d.rules) | {"R6"})
        d.reason = (_approval_reason(prior, total, cfg, "A refund") + " " + note).strip()
    return d
