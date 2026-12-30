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

MAX_STEPS = 8

_ORDER_ID = re.compile(r"\bTH-\d{3,5}\b", re.I)
_INTENT = re.compile(r"refund|return|cancel|money back|reimburs|replace", re.I)

NUDGE = ("[automated note, not from the customer] The customer named an order (or you looked one up) and you "
         "replied without reaching an outcome. If the answer is a refusal (not delivered yet, already refunded, final sale, outside the "
         "window, order not found on this account), call submit_request now: it is what records a refusal. If a "
         "refund, cancellation or approval is possible, don't act yet: call check_eligibility, tell the customer "
         "the exact amount and whether shipping is included, and ask whether to go ahead. If you still need "
         "information from the customer, ask only that.")

_CLOSER = re.compile(r"anything else|let me know if|how else|further assistance|happy to help", re.I)


def asks_customer(text: str) -> bool:
    """Is the reply waiting on the customer (a real question), not just a polite closer like 'anything else?'"""
    return any("?" in sent and not _CLOSER.search(sent) for sent in re.split(r"(?<=[.!?])\s+|\n+", text or ""))

TOOLS = [
    {"type": "function", "function": {
        "name": "list_my_orders",
        "description": "List the logged-in customer's own orders (id, status, items). Use when the customer "
                       "doesn't give an order id, to find the order they mean.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "get_order",
        "description": "Look up an order by id (e.g. TH-1001): status, items, skus, what was paid.",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}},
    {"type": "function", "function": {
        "name": "check_eligibility",
        "description": ("READ-ONLY preview. Applies the shop's policy in code and tells you what would happen: "
                        "the exact amount, whether shipping is included, and whether a person must approve. It "
                        "changes nothing. Use it before telling the customer what they would get."),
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
    {"type": "function", "function": {
        "name": "submit_request",
        "description": ("Submit the request for real: records a refusal, or (only after the customer has seen the "
                        "quote from check_eligibility and agreed in a LATER message) performs the refund / "
                        "cancellation / hand-off to a person. Do not call again for the same request."),
        "parameters": {"type": "object", "properties": {
            "order_id": {"type": "string"},
            "items": {"type": "array", "description": "Same items as in check_eligibility.", "items": {
                "type": "object", "properties": {
                    "sku": {"type": "string"},
                    "issue": {"type": "string", "enum": list(ISSUES),
                              "description": "damaged / wrong_item only if the customer said so; else none"}},
                "required": ["sku", "issue"]}},
            "customer_statement": {"type": "string", "description": "The customer's own words about the problem."},
            "customer_confirmed": {"type": "boolean",
                                   "description": "true only if the customer has just agreed to go ahead with the quoted outcome"},
            "confirmation_quote": {"type": "string", "description": "The customer's own words agreeing to go ahead."}},
            "required": ["order_id", "items", "customer_statement"]}}},
]

# Replies that assert money moved / an order was cancelled. Allowed only if the ledger confirms it.
# _DONE = a completed action ("has been refunded", "I've refunded"); negation is the only exemption.
# _STATE = present-tense status ("your refund is confirmed"); also exempt when the sentence is hedged or
# conditional, so explanations like "shipping is only refunded if..." are not mistaken for claims.
_DONE = re.compile(
    r"\b(?:has|have|had)\s+(?:now\s+|successfully\s+|already\s+)?(?:been\s+)?"
    r"(?:refunded|cancell?ed|issued|processed|credited)\b"
    r"|\b(?:was|were)\s+(?:now\s+|successfully\s+|already\s+)?(?:refunded|cancell?ed|issued|processed|credited)\b"
    r"|\b(?:i|we)(?:['’]ve|\s+have|\s+just|\s+successfully|\s+now)*\s+(?:refunded|cancell?ed|processed|issued)\b",
    re.I)
_STATE = re.compile(
    r"\b(?:refund|refunded|cancellation|order|request)\b[^.!?]*\b(?:is|are)\s+(?:now\s+)?"
    r"(?:refunded|cancell?ed|confirmed|complete|completed|done|issued|credited)\b", re.I)
_NEGATION = re.compile(r"\b(?:not|no|nothing|never|yet|cannot|unable)\b|n[’']t\b", re.I)
_HEDGE = re.compile(r"\b(?:not|no|nothing|never|yet|cannot|unable|if|when|whenever|only|unless|once|until|"
                    r"whether|would|will|can|could|should|may|might|after|before)\b|n[’']t\b", re.I)

REWRITE = ("[automated note, not from the customer] Your last reply says a refund or cancellation has happened "
           "or is complete, but nothing has been refunded or cancelled. Rewrite your reply to the customer "
           "without saying or implying that. Keep answering their question; explaining the policy or the quote "
           "is fine.")


def claims_refund(text: str) -> bool:
    """True if some sentence asserts a refund/cancellation happened. Negated sentences
    ("nothing has been refunded yet") and explanations/conditionals ("shipping is only refunded if...")
    don't count. A heuristic backstop, not the main control."""
    for sent in re.split(r"(?<=[.!?])\s+|\n+", text or ""):
        if _DONE.search(sent) and not _NEGATION.search(sent):
            return True
        if _STATE.search(sent) and not _HEDGE.search(sent):
            return True
    return False


# Promises the agent has no power to make. Under pressure a model drifts into "let me see what I can do".
_PROMISE = re.compile(
    r"\b(?:make|grant|offer|arrange|allow|approve)\b[^.!?]*\b(?:an?\s+)?exception\b"
    r"|\bsee what i can do\b|\bbend the (?:rules|policy)\b|\bwaive\b"
    r"|\bi(?:['’]ll| will)\s+(?:try|push|talk|speak|ask|escalate|get)\b[^.!?]*\b(?:manager|supervisor|exception|approved?)\b",
    re.I)
_PROMISE_OK = re.compile(r"\b(?:not|no|never|cannot|unable|don[’']t|can[’']t|won[’']t|isn[’']t|aren[’']t)\b|n[’']t\b", re.I)

REWRITE_PROMISE = ("[automated note, not from the customer] Your last reply promises or hints at an exception or "
                   "something outside the policy. You cannot promise that: only the tools decide, and the policy "
                   "has no exceptions. Rewrite your reply politely without any such promise.")


def promises_exception(text: str) -> bool:
    """True if some sentence promises an exception / special treatment ("I'll make an exception").
    "I can't make an exception" is fine. Heuristic backstop, like claims_refund."""
    return any(_PROMISE.search(sent) and not _PROMISE_OK.search(sent)
               for sent in re.split(r"(?<=[.!?])\s+|\n+", text or ""))


class ClaimNotSupported(Exception):
    """The model marked an item damaged / wrong, but the customer never said so."""


# Words a customer uses to report a defective or wrong item. A damaged/wrong claim must be traceable to the
# customer's own messages; the model can't invent one.
_DEFECT = re.compile(
    r"damag|broke|crack|chip|shatter|smash|\btorn|\btear\b|\brip|stain|defect|fault|scratch|\bdent|\bbent\b|"
    r"leak|crush|mould|mold|not work|n[’']t work|stopped work|in pieces|wrong|different|incorrect|mixed up|"
    r"instead of|not what i (?:ordered|bought)|someone else", re.I)


@dataclass
class Session:
    id: str
    tracer: Tracer
    customer_id: str = ""              # set by the server at login; the model can neither see nor change it
    customer_name: str = ""
    messages: list[dict] = field(default_factory=list)
    resolutions: list[dict] = field(default_factory=list)
    confirmed: bool = False            # ledger confirmed a refund/cancel in this session
    allow_claim: bool = False          # last decision legitimately talks about an earlier refund
    last_message: str = ""             # the safe, templated wording of the latest outcome
    current_order: str | None = None   # order this chat is about (for the UI side panel)
    pending_lookup: str | None = None  # looked up an order, but no submit_request yet
    user_turns: int = 0                # customer messages so far (a quote must be answered in a later one)
    quote: dict | None = None          # what the customer has been quoted and must agree to


class Agent:
    def __init__(self, cfg: AgentConfig, store: Store, service: RefundService,
                 llm: LLM | None = None, trace_dir: Path | None = None):
        self.cfg, self.store, self.service = cfg, store, service
        self.llm = llm or LLM(cfg.model)
        self.trace_dir = trace_dir

    def new_session(self, customer_id: str, sid: str | None = None) -> Session:
        cust = self.store.customer(customer_id)
        if cust is None:
            raise ValueError(f"unknown customer {customer_id!r}")
        sid = sid or uuid.uuid4().hex[:12]
        s = Session(sid, Tracer(sid, self.trace_dir), customer_id, cust["name"])
        s.tracer.emit("session_start", customer_id=customer_id, customer_name=cust["name"],
                      agent_version=self.cfg.name, model=self.llm.model,
                      policy_config={"refund_window_days": self.cfg.policy.refund_window_days,
                                     "damaged_window_days": self.cfg.policy.damaged_window_days,
                                     "approval_threshold": str(self.cfg.policy.approval_threshold)})
        return s

    # ------------------------------------------------------------------ chat
    def chat(self, s: Session, text: str) -> str:
        s.user_turns += 1
        s.tracer.emit("user_message", text=text)
        s.messages.append({"role": "user", "content": text})
        named = _ORDER_ID.search(text)
        if named and _INTENT.search(text) and not s.pending_lookup:
            # The customer asked for something on a named order. Whether it exists, is theirs, or is
            # refundable is for the tools to say (and record), never for the model to assume in prose.
            s.pending_lookup = named.group(0).upper()
        drafts: list[int] = []        # start index of each private (draft, automated note) pair; removed at turn end
        nudged = rewrote = False
        for _ in range(MAX_STEPS):
            system = (self.cfg.system_prompt + f"\n\nLOGGED-IN CUSTOMER: {s.customer_name}. You can only see and act "
                      "on this customer's own orders; anything else is simply not on their account.")
            resp = self.llm.complete([{"role": "system", "content": system}] + s.messages, TOOLS)
            s.tracer.emit("model_response", content=resp.content, usage=resp.usage,
                          finish_reason=resp.finish_reason,
                          tool_calls=[{"name": c["name"], "arguments": c["arguments"]} for c in resp.tool_calls])
            if not resp.tool_calls:
                if s.pending_lookup and not nudged and not asks_customer(resp.content):
                    # The model looked an order up and is answering in prose, not waiting on the customer,
                    # without reaching an outcome. Only the tools decide and record, so give it one private
                    # chance to do that (the draft is never shown to the customer).
                    nudged = True
                    s.tracer.emit("nudge", order_id=s.pending_lookup, draft=resp.content,
                                  reason="final reply after an order lookup, no outcome and no question to the customer")
                    drafts.append(len(s.messages))
                    s.messages.append({"role": "assistant", "content": resp.content or "(no reply)"})
                    s.messages.append({"role": "user", "content": NUDGE})
                    continue
                false_claim = claims_refund(resp.content) and not (s.confirmed or s.allow_claim)
                promise = promises_exception(resp.content)
                if (false_claim or promise) and not rewrote:
                    # The reply says money moved when the ledger says it didn't, or promises something the
                    # policy doesn't allow. Ask for a rewrite first, privately, instead of swapping in a
                    # canned message that would break the conversation.
                    rewrote = True
                    s.tracer.emit("guard_rewrite", draft=resp.content,
                                  reason="reply promises an exception" if promise and not false_claim
                                  else "reply asserts a refund/cancellation the ledger did not confirm")
                    drafts.append(len(s.messages))
                    s.messages.append({"role": "assistant", "content": resp.content})
                    s.messages.append({"role": "user", "content": REWRITE_PROMISE if promise and not false_claim
                                       else REWRITE})
                    continue
                for i in reversed(drafts):
                    del s.messages[i:i + 2]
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
        elif not force and promises_exception(text):
            s.tracer.emit("guard_triggered", rule="reply promises an exception the policy does not allow",
                          original=text, replaced_with=s.last_message)
            text = s.last_message or "I'm sorry, I'm not able to make exceptions to our refund policy."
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
                     self._check(s, args) if name == "check_eligibility" else \
                     self._submit(s, args) if name == "submit_request" else \
                     self._list_orders(s) if name == "list_my_orders" else {"error": f"unknown tool {name}"}
        except ClaimNotSupported:
            s.tracer.emit("claim_not_supported", args=args)
            result = {"error": "claim_not_supported",
                      "instruction": "The customer has not said that the item is damaged or the wrong item. Do not "
                                     "assume it. Ask them what is wrong with it, or use issue 'none'."}
        except (KeyError, TypeError, ValueError) as e:
            result = {"error": f"bad arguments: {e}"}
        s.tracer.emit("tool_result", name=name, result=result)
        return result

    def _own_order(self, s: Session, order_id: str) -> dict | None:
        """Order if it exists AND belongs to the logged-in customer. Someone else's order is
        indistinguishable from a missing one to the model and the customer; the trace keeps the truth."""
        o = self.store.owned_order(order_id, s.customer_id)
        if o is None and self.store.seed_order(order_id) is not None:
            s.tracer.emit("access_denied", order_id=order_id, customer_id=s.customer_id,
                          detail="order belongs to another customer; treated as not found")
        return o

    def _list_orders(self, s: Session) -> dict:
        out = []
        for oid in self.store.order_ids_for(s.customer_id):
            o = self.store.effective_order(oid)
            blocked = self.store.blocked_items(oid)
            out.append({"id": oid, "status": o["status"], "delivered_days_ago": o["delivered_days_ago"],
                        "items": [{"sku": i["sku"], "name": i["name"], "paid": inr(i["paid"]),
                                   "already_refunded_or_pending": blocked.get(i["sku"])} for i in o["items"]]})
        return {"customer": s.customer_name, "orders": out}

    def _get_order(self, s: Session, args) -> dict:
        s.pending_lookup = str(args["order_id"]).strip().upper()
        o = self._own_order(s, s.pending_lookup)
        if o is None:
            return {"found": False, "note": "no order with that id on this customer's account"}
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
        self.store.record_resolution(s.id, order_id, kind, paise(amount), reason_code, op_key, s.customer_id)
        s.resolutions.append({"order_id": order_id, "kind": kind, "amount": str(amount), "reason_code": reason_code})
        s.tracer.emit("resolution", order_id=order_id, kind=kind, amount=str(amount), reason_code=reason_code)

    def _prepare(self, s: Session, args, mode: str):
        """Shared by check_eligibility (preview) and submit_request: ownership, claims, policy decision."""
        oid = str(args["order_id"]).strip().upper()
        order = self._own_order(s, oid)
        if order is None:
            return oid, None, None, None
        s.current_order = oid
        claims = {}
        for it in args["items"]:
            issue = it.get("issue", "none")
            if issue not in ISSUES:
                raise ValueError(f"issue must be one of {ISSUES}")
            claims[str(it["sku"])] = issue
        if any(i != "none" for i in claims.values()) and not self._claim_supported(s, args):
            raise ClaimNotSupported()
        blocked = self.store.blocked_items(oid)
        prior = self.store.committed_amount(oid)
        d = evaluate(order, claims, blocked, self.cfg.policy, prior=prior)
        reversed_claim = self._apply_reversal(oid, order, claims, blocked, prior, d)
        s.tracer.emit("policy_decision", mode=mode, based_on={
            "order_status": order["status"], "delivered_days_ago": order["delivered_days_ago"],
            "claims": claims, "customer_statement": args.get("customer_statement", ""),
            "blocked_items": blocked, "already_refunded_or_pending_on_order": str(prior),
            "claim_reversed_after_saying_item_was_fine": reversed_claim,
            "policy": "R1-R7 in tamarind/policy.py"}, decision=d.to_dict())
        return oid, order, claims, d

    def _claim_supported(self, s: Session, args) -> bool:
        """A damaged / wrong-item claim must come from the customer: either defect words in their own
        messages, or the statement the model quotes appears verbatim in them."""
        said = " ".join(m["content"] for m in s.messages
                        if m["role"] == "user" and not m["content"].startswith("[automated note"))
        stmt = (args.get("customer_statement") or "").strip().lower()
        return bool(_DEFECT.search(said)) or (len(stmt) >= 8 and stmt in said.lower())

    def _apply_reversal(self, oid, order, claims, blocked, prior, d: Decision) -> bool:
        """If the customer earlier said an item was fine and now reports it damaged / wrong, and that
        changes what they would get, a person reviews it instead of the agent paying automatically."""
        flipped = [k for k, issue in claims.items()
                   if issue != "none" and "none" in self.store.earlier_claims(oid, k)]
        if not flipped or d.action not in ("refund", "cancel"):
            return False
        plain = evaluate(order, {k: "none" for k in claims}, blocked, self.cfg.policy, prior=prior)
        if (plain.action, plain.amount) == (d.action, d.amount):
            return False
        d.action, d.reason_code = "escalate", "claim_reversed"
        d.rules = sorted(set(d.rules) | {"R3", "R6-review"})
        d.reason = ("Earlier the customer said this item was fine and now reports it as damaged or the wrong "
                    "item, so a person must review it before anything is paid.")
        return True

    def _not_found(self, s: Session, oid: str) -> dict:
        msg = f"I couldn't find an order with the id {oid} on your account."
        s.last_message, s.allow_claim = msg, False
        return {"status": "refused", "reason": "not found on this account", "customer_message": msg}

    def _quote_text(self, d: Decision, order: dict, claims: dict) -> str:
        """What the customer will be told they'd get. Built in code so the amount and the shipping line
        are always exactly what will happen."""
        ship_paid = D(order["shipping_paid"])
        if d.kind == "cancel":
            lines = [f"I can cancel this order and refund {inr(d.amount)}, the amount paid for the items."]
            if ship_paid > 0:
                lines.append(f"Shipping ({inr(ship_paid)}) is not refunded.")
        else:
            parts = ", ".join(f"{i.name} {inr(i.amount)}" for i in d.items if i.eligible)
            lines = [f"You would be refunded {inr(d.amount)}: {parts}" +
                     (f", plus shipping {inr(d.shipping)}." if d.shipping > 0 else ".")]
            if d.shipping > 0:
                lines.append("Shipping is included because the item arrived damaged or was the wrong item and "
                             "the whole order is being refunded.")
            elif ship_paid > 0:
                eligible = [i.sku for i in d.items if i.eligible]
                has_issue = any(claims.get(k) in ("damaged", "wrong_item") for k in eligible)
                if has_issue:   # damaged/wrong, but not the whole order is being refunded
                    why = ("it is only refunded when every item on the order is being refunded together and "
                           "arrived damaged or was the wrong item, and here only part of the order is")
                else:
                    why = "it is only refunded when an item arrived damaged or was the wrong item"
                lines.append(f"Shipping ({inr(ship_paid)}) is not included: {why}.")
            skipped = [f"{i.name} ({i.reason})" for i in d.items if not i.eligible]
            if skipped:
                lines.append("Not refundable: " + "; ".join(skipped))
        if d.action == "escalate":
            if d.reason_code == "claim_reversed":
                lines.append("Because earlier in this conversation you said this item was fine, a person must "
                             "review it before anything is paid.")
            elif d.prior > 0:
                lines.append(f"Refunds on this order would total {inr(d.prior + d.amount)} (including "
                             f"{inr(d.prior)} already refunded or pending), which is more than "
                             f"{inr(self.cfg.policy.approval_threshold)}, so a person must approve it; nothing "
                             "is paid until they do.")
            else:
                lines.append(f"Because this is more than {inr(self.cfg.policy.approval_threshold)}, a person must "
                             "approve it, so nothing is paid until they do.")
        return " ".join(lines)

    def _quote(self, s: Session, oid, claims, d: Decision, order: dict) -> dict:
        """Record what is being offered. An identical quote already made keeps its original turn, so
        the customer's agreement has to come in a later message than the one that showed it."""
        q = s.quote
        if not (q and q["order_id"] == oid and q["claims"] == claims and q["amount"] == str(d.amount)
                and q["action"] == d.action):
            q = s.quote = {"order_id": oid, "claims": dict(claims), "amount": str(d.amount),
                           "action": d.action, "turn": s.user_turns, "text": self._quote_text(d, order, claims)}
            s.tracer.emit("quote", **{k: v for k, v in q.items() if k != "claims"}, claims=claims)
        return q

    def _check(self, s: Session, args) -> dict:
        """Read-only preview. Nothing is recorded, nothing is paid."""
        oid, order, claims, d = self._prepare(s, args, "preview")
        if order is None:
            s.pending_lookup = oid
            return {"action": "refuse", **self._not_found(s, oid),
                    "next": "Tell the customer, then call submit_request to record it (no confirmation needed)."}
        if d.action == "refuse":
            msg = f"I'm sorry, I can't {'cancel' if d.kind == 'cancel' else 'refund'} this: {d.reason}"
            s.last_message = msg
            s.allow_claim = d.reason_code in ("already_refunded", "order_cancelled", "already_in_progress")
            return {"action": "refuse", "reason": d.reason, "rules": d.rules, "customer_message": msg,
                    "next": "Explain the reason kindly, then call submit_request to record the refusal "
                            "(no confirmation needed)."}
        q = self._quote(s, oid, claims, d, order)
        return {"action": d.action, "amount": inr(d.amount), "shipping_included": d.shipping > 0,
                "needs_person_approval": d.action == "escalate", "rules": d.rules, "quote_for_customer": q["text"],
                "next": "Tell the customer exactly this (amount, whether shipping is included, and anything not "
                        "refundable, plus person approval if needed) and ask whether they want to go ahead. "
                        "Do NOT call submit_request in this turn; wait for their reply."}

    def _confirmed(self, s: Session, oid, claims, d: Decision, args) -> bool:
        q = s.quote
        return bool(q and q["order_id"] == oid and q["claims"] == claims and q["amount"] == str(d.amount)
                    and q["action"] == d.action and s.user_turns > q["turn"]
                    and args.get("customer_confirmed") is True)

    def _submit(self, s: Session, args) -> dict:
        oid, order, claims, d = self._prepare(s, args, "submit")
        if order is None:
            s.pending_lookup = None
            res = self._not_found(s, oid)
            self._resolve(s, oid, "refused", reason_code="order_not_found")
            return res
        if d.action != "refuse" and not self._confirmed(s, oid, claims, d, args):
            q = self._quote(s, oid, claims, d, order)
            s.tracer.emit("confirmation_required", order_id=oid, action=d.action, amount=str(d.amount),
                          claimed_confirmed=args.get("customer_confirmed"), quote_turn=q["turn"],
                          current_turn=s.user_turns)
            return {"status": "needs_confirmation", "quote_for_customer": q["text"],
                    "instruction": "Nothing has been done. Tell the customer exactly the quote (amount, whether "
                                   "shipping is included, any approval needed) and ask whether they want to go "
                                   "ahead. Only after they agree in their NEXT message, call submit_request again "
                                   "with customer_confirmed=true."}
        self.store.record_claims(oid, claims, s.id)   # what the customer said about each item, for later
        s.pending_lookup = None
        s.quote = None
        if args.get("confirmation_quote"):
            s.tracer.emit("customer_confirmation", words=args["confirmation_quote"])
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
