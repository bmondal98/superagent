"""FastAPI app: a plain chat page, a trace viewer, and a few demo controls."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import config
from .agent import Agent
from .payments import MODES, FakePaymentProvider
from .refunds import RefundService
from .store import Store
from .trace import read_trace
from .versions import get_version

STATIC = Path(__file__).parent / "static"

store = Store(config.ORDERS_PATH, config.LEDGER_DB)
provider = FakePaymentProvider(failure_rate=config.PAYMENT_FAILURE_RATE)
service = RefundService(store, provider)
agent = Agent(get_version(config.AGENT_VERSION), store, service, trace_dir=config.TRACE_DIR)
sessions: dict = {}

app = FastAPI(title="Tamarind Home refund agent")


class LoginIn(BaseModel):
    customer_id: str


class ChatIn(BaseModel):
    session_id: str
    message: str


def _session(sid: str):
    s = sessions.get(sid)
    if s is None:
        raise HTTPException(404, "unknown or expired session; log in again")
    return s


def _summary(o: dict, blocked: dict) -> dict:
    return {"id": o["id"], "status": o["status"], "delivered_days_ago": o["delivered_days_ago"],
            "items": [i["name"] for i in o["items"]],
            "paid": str(sum((i["paid"] for i in o["items"]), 0)),
            "refunded_items": sum(1 for i in o["items"] if blocked.get(i["sku"]) == "refunded")}


def _orders_for(s) -> list[dict]:
    out = []
    for oid in store.order_ids_for(s.customer_id):
        out.append(_summary(store.effective_order(oid), store.blocked_items(oid)))
    return out


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/trace/{sid}")
def trace_page(sid: str):
    return FileResponse(STATIC / "trace.html")


@app.get("/api/customers")
def customers():
    return store.customers()


@app.post("/api/login")
def login(body: LoginIn):
    """Demo login: picks who the customer is. The session, not the request, carries identity from here on."""
    cust = store.customer(body.customer_id)
    if cust is None:
        raise HTTPException(400, "unknown customer")
    s = agent.new_session(body.customer_id)
    sessions[s.id] = s
    return {"session_id": s.id, "customer": cust, "orders": _orders_for(s)}


@app.post("/api/chat")
def chat(body: ChatIn):
    s = _session(body.session_id)
    reply = agent.chat(s, body.message)
    return {"session_id": s.id, "reply": reply, "resolutions": s.resolutions, "order_id": s.current_order,
            "orders": _orders_for(s)}


@app.get("/api/orders")
def orders(session_id: str):
    return _orders_for(_session(session_id))


@app.get("/api/order/{order_id}")
def order_view(order_id: str, session_id: str):
    """One of the logged-in customer's orders as the shop sees it now: seed data + ledger."""
    s = _session(session_id)
    o = store.owned_order(order_id.upper(), s.customer_id)
    if o is None:
        raise HTTPException(404, "no such order")
    blocked = store.blocked_items(o["id"])
    ops = store.operations(o["id"])
    return {
        "id": o["id"], "status": o["status"], "delivered_days_ago": o["delivered_days_ago"],
        "shipping_paid": str(o["shipping_paid"]), "gift_message": o["gift_message"],
        "items": [{"sku": i["sku"], "name": i["name"], "list_price": str(i["list_price"]),
                   "paid": str(i["paid"]), "final_sale": i["final_sale"],
                   "state": blocked.get(i["sku"])} for i in o["items"]],
        "refunds_before": [{"sku": r["sku"], "amount": str(r["amount"]), "days_ago": r["days_ago"]}
                           for r in o["refunds"]],
        "operations": [{"kind": p["kind"], "status": p["status"], "amount": p["amount_paise"] / 100,
                        "attempts": p["attempts"]} for p in ops],
    }


@app.get("/api/trace/{sid}")
def trace(sid: str):
    events = read_trace(sid, config.TRACE_DIR)
    if not events:
        raise HTTPException(404, "no such session")
    return events


@app.get("/api/state")
def state():
    """Ledger + what the fake provider says really moved: lets you see the two agree."""
    return {"agent_version": agent.cfg.name, "model": agent.llm.model,
            "payment_failure_rate": provider.failure_rate,
            "ledger": store.operations(), "provider_money_moved": [
                {"key": k, "rupees": a / 100} for k, a in provider.events]}


class FaultIn(BaseModel):
    modes: list[str]            # e.g. ["timeout_after"]; consumed by the next payment calls
    lookup_modes: list[str] = []


@app.post("/api/demo/fault")
def inject_fault(body: FaultIn):
    bad = [m for m in body.modes if m not in MODES] + [m for m in body.lookup_modes if m not in ("ok", "error")]
    if bad:
        raise HTTPException(400, f"unknown modes {bad}; payments: {MODES}, lookup: ok|error")
    provider.script(body.modes)
    provider.script_lookup(body.lookup_modes)
    return {"next_payment_calls": body.modes, "next_lookups": body.lookup_modes}


@app.post("/api/demo/reconcile")
def reconcile():
    return {"reconciled": service.reconcile()}


@app.post("/api/demo/reset")
def reset():
    store.reset()
    provider.events.clear()
    provider._refs.clear()
    sessions.clear()
    return {"ok": True}
