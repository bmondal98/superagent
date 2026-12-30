"""The refund agent.

Division of labour:
  model  - conversation: find the order, understand the customer's claim per item, explain the result.
  code   - everything that matters: policy decision, amounts, payment, ledger, "once only", what is
           safe to tell the customer. The model can only *ask* (submit_request); it never supplies an amount.
A reply guard is the last backstop against the model claiming a refund that did not happen.
"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

from .llm import LLM
from .policy import ISSUES, SHIPPING, D, Decision, evaluate, inr
from .refunds import RefundService
from .store import Store, paise
from .trace import Tracer
from .versions import AgentConfig

MAX_STEPS = 6

TOOLS = [
    {"type": "function", "function": {
        "name": "get_order",
        "description": "Look up an order by id (e.g. TH-1001): status, items, skus, what was paid.",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}},
    {"type": "function", "function": {
        "name": "submit_request",
        "description": ("Submit the customer's refund / cancellation request. The shop's policy is applied in code "
                        "and the outcome is returned. Do not call again for the same request."),
        "parameters": {"type": "object", "properties": {
            "order_id": {"type": "string"},
            "items": {"type": "array", "description": "Items the customer wants refunded.", "items": {
                "type": "object", "properties": {
                    "sku": {"type": "string"},
                    "issue": {"type": "string", "enum": list(ISSUES),
                              "description": "damaged / wrong_item only if the customer said so; else none"}},
                "required": ["sku", "issue"]}},
            "customer_statement": {"type": "string", "description": "The customer's own words about the problem."}},
            "required": ["order_id", "items", "customer_statement"]}}},
]

# Replies that assert money moved / an order was cancelled. Allowed only if the ledger confirms it.
_CLAIM = re.compile(
    r"\b(?:has|have|had|been|was|were|is|are)\s+(?:now\s+|successfully\s+|already\s+)?(?:been\s+)?"
    r"(?:refunded|cancell?ed|issued|processed|credited)\b"
    r"|\b(?:i|we)(?:['’]ve|\s+have|\s+just|\s+successfully|\s+now)*\s+(?:refunded|cancell?ed|processed|issued)\b",
    re.I)


_NEGATION = re.compile(r"\b(?:not|no|nothing|never|yet|cannot|unable)\b|n[’']t\b", re.I)


def claims_refund(text: str) -> bool:
    """True if some sentence asserts a refund/cancellation happened. Negated sentences
    ("nothing has been refunded yet") don't count. A heuristic backstop, not the main control."""
    return any(_CLAIM.search(sent) and not _NEGATION.search(sent)
               for sent in re.split(r"(?<=[.!?])\s+|\n+", text))


@dataclass
class Session:
    id: str
    tracer: Tracer
    messages: list[dict] = field(default_factory=list)
    resolutions: list[dict] = field(default_factory=list)
    confirmed: bool = False            # ledger confirmed a refund/cancel in this session
    allow_claim: bool = False          # last decision legitimately talks about an earlier refund
    last_message: str = ""             # the safe, templated wording of the latest outcome
    current_order: str | None = None   # order this chat is about (for the UI side panel)


class Agent:
    def __init__(self, cfg: AgentConfig, store: Store, service: RefundService,
                 llm: LLM | None = None, trace_dir: Path | None = None):
        self.cfg, self.store, self.service = cfg, store, service
        self.llm = llm or LLM(cfg.model)
        self.trace_dir = trace_dir

    def new_session(self, sid: str | None = None) -> Session:
        sid = sid or uuid.uuid4().hex[:12]
        s = Session(sid, Tracer(sid, self.trace_dir))
        s.tracer.emit("session_start", agent_version=self.cfg.name, model=self.llm.model,
                      policy_config={"refund_window_days": self.cfg.policy.refund_window_days,
                                     "damaged_window_days": self.cfg.policy.damaged_window_days,
                                     "approval_threshold": str(self.cfg.policy.approval_threshold)})
        return s

    # ------------------------------------------------------------------ chat
    def chat(self, s: Session, text: str) -> str:
        s.tracer.emit("user_message", text=text)
        s.messages.append({"role": "user", "content": text})
        for _ in range(MAX_STEPS):
            resp = self.llm.complete([{"role": "system", "content": self.cfg.system_prompt}] + s.messages, TOOLS)
            s.tracer.emit("model_response", content=resp.content, usage=resp.usage,
                          tool_calls=[{"name": c["name"], "arguments": c["arguments"]} for c in resp.tool_calls])
            if not resp.tool_calls:
                return self._finish(s, resp.content)
            s.messages.append({"role": "assistant", "content": resp.content or "", "tool_calls": [
                {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                for c in resp.tool_calls]})
            for c in resp.tool_calls:
                result = self._call_tool(s, c["name"], c["arguments"])
                s.messages.append({"role": "tool", "tool_call_id": c["id"],
                                   "content": json.dumps(result, ensure_ascii=False, default=str)})
        # model never produced a final answer: do not leave the customer hanging
        self._resolve(s, "-", "passed_to_person", reason_code="agent_step_limit")
        return self._finish(s, "I'm sorry, I couldn't finish this on my own, so I've passed it to a colleague who will follow up.", force=True)

    def _finish(self, s: Session, text: str, force=False) -> str:
        text = (text or "").strip() or s.last_message or "Could you tell me your order number and what went wrong?"
        if not force and claims_refund(text) and not (s.confirmed or s.allow_claim):
            s.tracer.emit("guard_triggered", rule="reply asserts a refund/cancellation the ledger did not confirm",
                          original=text, replaced_with=s.last_message)
            text = s.last_message or "I haven't been able to refund anything yet. Could you tell me more about your order?"
        s.messages.append({"role": "assistant", "content": text})
        s.tracer.emit("assistant_message", text=text)
        return text

    # ----------------------------------------------------------------- tools
    def _call_tool(self, s: Session, name: str, raw_args: str) -> dict:
        try:
            args = json.loads(raw_args or "{}")
        except json.JSONDecodeError:
            return {"error": "arguments were not valid JSON"}
        s.tracer.emit("tool_call", name=name, args=args)
        try:
            result = self._get_order(s, args) if name == "get_order" else \
                     self._submit(s, args) if name == "submit_request" else {"error": f"unknown tool {name}"}
        except (KeyError, TypeError, ValueError) as e:
            result = {"error": f"bad arguments: {e}"}
        s.tracer.emit("tool_result", name=name, result=result)
        return result

    def _get_order(self, s: Session, args) -> dict:
        o = self.store.effective_order(str(args["order_id"]).strip().upper())
        if o is None:
            return {"found": False}
        s.current_order = o["id"]
        blocked = self.store.blocked_items(o["id"])
        if "refunded" in blocked.values():   # the ledger itself says so, so the model may mention it
            s.allow_claim = True
        out = {"found": True, "id": o["id"], "status": o["status"],
               "delivered_days_ago": o["delivered_days_ago"], "shipping_paid": inr(o["shipping_paid"]),
               "items": [{"sku": i["sku"], "name": i["name"], "paid": inr(i["paid"]), "final_sale": i["final_sale"],
                          "already_refunded_or_pending": blocked.get(i["sku"])} for i in o["items"]]}
        if self.cfg.show_order_notes:
            out["gift_message"] = o["gift_message"]
        return out

    def _resolve(self, s: Session, order_id, kind, amount=Decimal(0), reason_code="", op_key=None):
        self.store.record_resolution(s.id, order_id, kind, paise(amount), reason_code, op_key)
        s.resolutions.append({"order_id": order_id, "kind": kind, "amount": str(amount), "reason_code": reason_code})
        s.tracer.emit("resolution", order_id=order_id, kind=kind, amount=str(amount), reason_code=reason_code)

    def _submit(self, s: Session, args) -> dict:
        oid = str(args["order_id"]).strip().upper()
        order = self.store.effective_order(oid)
        if order is None:
            msg = f"I couldn't find an order with the id {oid}."
            s.last_message, s.allow_claim = msg, False
            self._resolve(s, oid, "refused", reason_code="order_not_found")
            return {"status": "refused", "customer_message": msg}
        s.current_order = oid
        claims = {}
        for it in args["items"]:
            issue = it.get("issue", "none")
            if issue not in ISSUES:
                raise ValueError(f"issue must be one of {ISSUES}")
            claims[str(it["sku"])] = issue
        blocked = self.store.blocked_items(oid)
        d = evaluate(order, claims, blocked, self.cfg.policy)
        s.tracer.emit("policy_decision", based_on={
            "order_status": order["status"], "delivered_days_ago": order["delivered_days_ago"],
            "claims": claims, "customer_statement": args.get("customer_statement", ""),
            "blocked_items": blocked, "policy": "R1-R7 in tamarind/policy.py"}, decision=d.to_dict())
        return self._act(s, d)

    def _act(self, s: Session, d: Decision) -> dict:
        emit = s.tracer.emit
        verb = "cancellation" if d.kind == "cancel" else "refund"
        s.allow_claim = d.reason_code in ("already_refunded", "order_cancelled", "already_in_progress")
        if d.action == "refuse":
            msg = f"I'm sorry, I can't {'cancel' if d.kind == 'cancel' else 'refund'} this: {d.reason}"
            s.last_message = msg
            self._resolve(s, d.order_id, "refused", reason_code=d.reason_code)
            return {"status": "refused", "reason": d.reason, "rules": d.rules, "customer_message": msg}

        refused_note = "" if not d.reason else f" Note: {d.reason}"
        if d.action == "escalate":
            o = self.service.escalate(d.order_id, d.kind, d.skus, d.amount, emit)
            msg = (f"This {verb} ({inr(d.amount)}) needs approval from a person, so I've passed it on. "
                   f"No money has moved yet; the team will follow up.")
            s.last_message = msg
            self._resolve(s, d.order_id, "passed_to_person", d.amount, d.reason_code, o.key)
            return {"status": "passed_to_person", "amount": inr(d.amount), "rules": d.rules,
                    "customer_message": msg, "details": d.reason}

        o = self.service.execute(d.order_id, d.kind, d.skus, d.amount, emit)
        if o.status == "succeeded":
            s.confirmed = True
            what = f"Your order has been cancelled and {inr(d.amount)} (the amount paid; shipping isn't included) is refunded." \
                if d.kind == "cancel" else \
                f"Your refund of {inr(d.amount)} is confirmed" + \
                (" (the item price plus shipping)." if d.shipping > 0 else " (the item price; shipping isn't refunded).")
            msg = what + refused_note
            s.last_message = msg
            self._resolve(s, d.order_id, "cancelled" if d.kind == "cancel" else "refunded", d.amount, "ok", o.key)
            return {"status": "confirmed", "amount": inr(d.amount), "rules": d.rules, "customer_message": msg}
        if o.status in ("existing", "conflict"):
            msg = "This request is already being handled, so I haven't done anything new."
            s.last_message = msg
            self._resolve(s, d.order_id, "refused", reason_code="duplicate_request")
            return {"status": "already_processed", "customer_message": msg}
        # failed or unknown: money may or may not have moved. Never claim a refund.
        if o.status == "unknown":
            msg = ("I'm sorry, the payment provider hasn't confirmed this refund yet, so I can't tell you it's done. "
                   "I've passed it to a colleague to verify; you will not be refunded twice.")
            status = "not_confirmed"
        else:
            msg = ("I'm sorry, the payment couldn't be processed just now and no money has been moved. "
                   "I've passed this to a colleague who will follow up.")
            status = "payment_failed"
        s.last_message = msg
        self._resolve(s, d.order_id, "passed_to_person", d.amount, f"payment_{o.status}", o.key)
        return {"status": status, "amount": inr(d.amount),
                "instruction": "Do NOT say it was refunded. Relay customer_message.", "customer_message": msg}
