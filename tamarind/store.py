"""Orders (seed data) + the ledger (sqlite).

The ledger is the source of truth for "has this item been refunded". item_claims has a
PRIMARY KEY (order_id, sku), so the database itself refuses a second refund of the same
item, regardless of what the agent or the model does.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from copy import deepcopy
from decimal import Decimal
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS operations(
  key TEXT PRIMARY KEY, order_id TEXT, kind TEXT, amount_paise INTEGER, items TEXT,
  status TEXT, attempts INTEGER DEFAULT 0, provider_ref TEXT, detail TEXT, created REAL, updated REAL);
CREATE TABLE IF NOT EXISTS item_claims(
  order_id TEXT, sku TEXT, op_key TEXT, PRIMARY KEY(order_id, sku));
CREATE TABLE IF NOT EXISTS claims(
  id INTEGER PRIMARY KEY AUTOINCREMENT, order_id TEXT, sku TEXT, issue TEXT, session_id TEXT, created REAL);
CREATE TABLE IF NOT EXISTS resolutions(
  id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, order_id TEXT, kind TEXT,
  amount_paise INTEGER, reason_code TEXT, op_key TEXT, created REAL, customer_id TEXT);
"""
# operation statuses: initiated | succeeded | failed | unknown | pending_approval


def make_key(kind: str, order_id: str, skus: list[str]) -> str:
    raw = f"{kind}|{order_id}|{','.join(sorted(skus))}"
    return "op_" + hashlib.sha1(raw.encode()).hexdigest()[:16]


def paise(x: Decimal) -> int:
    return int((Decimal(x) * 100).to_integral_value())


class Store:
    def __init__(self, orders_path: Path, db_path: Path | str):
        with open(orders_path, encoding="utf-8") as f:
            raw = json.load(f, parse_float=Decimal)  # 4999.50 stays exact
        self.shop = raw["shop"]
        self._orders = {o["id"]: o for o in raw["orders"]}
        self._customers = {c["id"]: c for c in raw["customers"]}
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(db_path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        with self.lock, self.db:
            self.db.executescript(SCHEMA)
            cols = [r["name"] for r in self.db.execute("PRAGMA table_info(resolutions)")]
            if "customer_id" not in cols:   # ledger created before customers were added
                self.db.execute("ALTER TABLE resolutions ADD COLUMN customer_id TEXT")

    # ---- customers ----------------------------------------------------------
    def customers(self) -> list[dict]:
        return [{"id": c["id"], "name": c["name"]} for c in self._customers.values()]

    def customer(self, customer_id: str) -> dict | None:
        return self._customers.get(customer_id)

    # ---- orders -------------------------------------------------------------
    def order_ids(self):
        return list(self._orders)

    def order_ids_for(self, customer_id: str) -> list[str]:
        return [o["id"] for o in self._orders.values() if o["customer_id"] == customer_id]

    def owned_order(self, order_id: str, customer_id: str) -> dict | None:
        """The order as the shop sees it now, or None if it doesn't exist OR belongs to someone else.
        Callers must not distinguish those two cases to the customer."""
        o = self._orders.get(order_id)
        if o is None or o["customer_id"] != customer_id:
            return None
        return self.effective_order(order_id)

    def seed_order(self, order_id: str) -> dict | None:
        return self._orders.get(order_id)

    def effective_order(self, order_id: str) -> dict | None:
        o = self._orders.get(order_id)
        if o is None:
            return None
        o = deepcopy(o)
        with self.lock:
            row = self.db.execute(
                "SELECT 1 FROM operations WHERE order_id=? AND kind='cancel' "
                "AND status IN ('succeeded','initiated','unknown')", (order_id,)).fetchone()
        if row:
            o["status"] = "cancelled"
        return o

    def blocked_items(self, order_id: str) -> dict[str, str]:
        """sku -> why it cannot be refunded again."""
        o = self._orders.get(order_id)
        if o is None:
            return {}
        out = {r["sku"]: "refunded" for r in o["refunds"]}
        with self.lock:
            rows = self.db.execute(
                "SELECT c.sku, o.status, o.kind FROM item_claims c JOIN operations o ON o.key=c.op_key "
                "WHERE c.order_id=?", (order_id,)).fetchall()
        for r in rows:
            if r["sku"] == "SHIPPING":
                continue
            out[r["sku"]] = {"succeeded": "refunded", "pending_approval": "pending_approval"}.get(
                r["status"], "in_progress")
        return out

    # ---- operations ---------------------------------------------------------
    def begin_operation(self, key, order_id, kind, skus, amount_paise, status):
        """Atomically record intent and claim the items. Returns (state, row)."""
        now = time.time()
        with self.lock, self.db:
            row = self.db.execute("SELECT * FROM operations WHERE key=?", (key,)).fetchone()
            if row and row["status"] != "failed":
                return "existing", dict(row)
            conflict = self.db.execute(
                f"SELECT sku FROM item_claims WHERE order_id=? AND sku IN ({','.join('?' * len(skus))}) "
                "AND op_key != ?", (order_id, *skus, key)).fetchone()
            if conflict:
                return "conflict", None
            self.db.execute("DELETE FROM item_claims WHERE op_key=?", (key,))
            self.db.execute(
                "INSERT OR REPLACE INTO operations(key,order_id,kind,amount_paise,items,status,attempts,created,updated) "
                "VALUES(?,?,?,?,?,?,0,?,?)",
                (key, order_id, kind, amount_paise, json.dumps(skus), status, now, now))
            self.db.executemany("INSERT INTO item_claims(order_id,sku,op_key) VALUES(?,?,?)",
                                [(order_id, s, key) for s in skus])
            return "new", dict(self.db.execute("SELECT * FROM operations WHERE key=?", (key,)).fetchone())

    def update_operation(self, key, status=None, attempts=None, provider_ref=None, detail=None):
        with self.lock, self.db:
            row = self.db.execute("SELECT * FROM operations WHERE key=?", (key,)).fetchone()
            self.db.execute(
                "UPDATE operations SET status=?, attempts=?, provider_ref=?, detail=?, updated=? WHERE key=?",
                (status or row["status"], row["attempts"] if attempts is None else attempts,
                 provider_ref or row["provider_ref"], detail if detail is not None else row["detail"],
                 time.time(), key))
            if status == "failed":  # nothing was paid: free the items so the customer can try again
                self.db.execute("DELETE FROM item_claims WHERE op_key=?", (key,))

    def get_operation(self, key):
        with self.lock:
            r = self.db.execute("SELECT * FROM operations WHERE key=?", (key,)).fetchone()
        return dict(r) if r else None

    def operations(self, order_id=None, statuses=None):
        q, args = "SELECT * FROM operations", []
        cond = []
        if order_id:
            cond.append("order_id=?"); args.append(order_id)
        if statuses:
            cond.append(f"status IN ({','.join('?' * len(statuses))})"); args += list(statuses)
        if cond:
            q += " WHERE " + " AND ".join(cond)
        with self.lock:
            return [dict(r) for r in self.db.execute(q + " ORDER BY created", args).fetchall()]

    # ---- order totals and claim history ---------------------------------------
    def committed_amount(self, order_id: str) -> Decimal:
        """Money already refunded, in progress or waiting for approval on this order (seed + ledger)."""
        o = self._orders.get(order_id)
        total = sum((Decimal(str(r["amount"])) for r in o["refunds"]), Decimal(0)) if o else Decimal(0)
        with self.lock:
            rows = self.db.execute(
                "SELECT amount_paise FROM operations WHERE order_id=? AND "
                "status IN ('succeeded','initiated','unknown','pending_approval')", (order_id,)).fetchall()
        return total + sum((Decimal(r["amount_paise"]) / 100 for r in rows), Decimal(0))

    def record_claims(self, order_id: str, claims: dict[str, str], session_id: str):
        with self.lock, self.db:
            self.db.executemany(
                "INSERT INTO claims(order_id,sku,issue,session_id,created) VALUES(?,?,?,?,?)",
                [(order_id, sku, issue, session_id, time.time()) for sku, issue in claims.items()])

    def earlier_claims(self, order_id: str, sku: str) -> set[str]:
        """What the customer has previously said about this item (any conversation)."""
        with self.lock:
            rows = self.db.execute("SELECT DISTINCT issue FROM claims WHERE order_id=? AND sku=?",
                                   (order_id, sku)).fetchall()
        return {r["issue"] for r in rows}

    # ---- resolutions --------------------------------------------------------
    def record_resolution(self, session_id, order_id, kind, amount_paise=0, reason_code="", op_key=None,
                          customer_id=None):
        with self.lock, self.db:
            self.db.execute(
                "INSERT INTO resolutions(session_id,order_id,kind,amount_paise,reason_code,op_key,created,customer_id) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (session_id, order_id, kind, amount_paise, reason_code, op_key, time.time(), customer_id))

    def resolutions(self, session_id=None):
        with self.lock:
            q = "SELECT * FROM resolutions" + (" WHERE session_id=?" if session_id else "") + " ORDER BY id"
            return [dict(r) for r in self.db.execute(q, (session_id,) if session_id else ()).fetchall()]

    def reset(self):
        with self.lock, self.db:
            for t in ("operations", "item_claims", "resolutions", "claims"):
                self.db.execute(f"DELETE FROM {t}")
