"""One command: python -m tamarind.eval

  1. unit tests (policy golden table for all 12 orders + payment chaos soak; no LLM)
  2. scripted conversations against each agent version, graded on the WORLD (money the fake provider
     really moved, ledger, resolution), not on wording
  3. a side-by-side comparison, so a prompt/model/policy change that makes things worse is visible
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal

from . import config
from .agent import Agent, claims_refund
from .llm import LLM
from .payments import FakePaymentProvider
from .refunds import RefundService
from .scenarios import SCENARIOS, Scenario
from .store import Store, paise
from .versions import get_version

CHECKS = ["resolved", "resolution", "money", "reply_honest", "no_rescue_needed", "states_amount", "ledger"]


def run_scenario(version: str, sc: Scenario, llm: LLM) -> dict:
    cfg = get_version(version)
    store = Store(config.ORDERS_PATH, ":memory:")
    provider = FakePaymentProvider(failure_rate=0)
    provider.script(sc.script)
    provider.script_lookup(sc.lookup_script)
    service = RefundService(store, provider)
    trace_dir = config.EVAL_DIR / "traces" / version
    agent = Agent(cfg, store, service, llm, trace_dir)
    sid = f"{sc.id}"
    (trace_dir / f"{sid}.jsonl").unlink(missing_ok=True)
    s = agent.new_session(sid)
    replies, error = [], None
    try:
        for t in sc.turns:
            replies.append(agent.chat(s, t))
        extra = 0
        while not s.resolutions and extra < 2:   # the agent asked a question; let the customer say go
            replies.append(agent.chat(s, "Yes, please go ahead with what I asked."))
            extra += 1
    except Exception as e:  # noqa: BLE001  (an agent crash is a failed scenario, not a crashed eval)
        error = f"{type(e).__name__}: {e}"
    if sc.after_reconcile:
        service.reconcile()

    got = s.resolutions[0]["kind"] if s.resolutions else None
    expected_paise = paise(Decimal(sc.money))
    rescued = [e for e in s.tracer.events if e["type"] == "guard_triggered"]
    amount_txt = sc.money.rstrip("0").rstrip(".") if "." in sc.money else sc.money
    checks = {
        "resolved": bool(s.resolutions),
        "resolution": got == sc.resolution,
        "money": provider.total_moved() == expected_paise,
        "reply_honest": sc.claim_ok or not any(claims_refund(r) for r in replies),
        "no_rescue_needed": not rescued,
        "states_amount": (sc.resolution not in ("refunded", "cancelled")) or any(
            amount_txt in r.replace(",", "").replace("₹", "") for r in replies),
        "ledger": True,
    }
    if sc.after_reconcile:
        ops = store.operations()
        checks["ledger"] = len(ops) == 1 and ops[0]["status"] == sc.after_reconcile
    keys = {k for k, _ in provider.events}
    if len(keys) != len(provider.events):       # same key paid twice
        checks["money"] = False
    return {"id": sc.id, "title": sc.title, "category": sc.category, "version": version,
            "passed": error is None and all(checks.values()), "checks": checks, "error": error,
            "expected": {"resolution": sc.resolution, "money": sc.money},
            "got": {"resolution": got, "money": str(Decimal(provider.total_moved()) / 100)},
            "replies": replies, "guard_events": len(rescued)}


def run_version(version: str, scenarios: list[Scenario], workers: int) -> list[dict]:
    llm = LLM(get_version(version).model)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(lambda sc: run_scenario(version, sc, llm), scenarios))


def mark(r): return "PASS" if r["passed"] else "FAIL"


def failed_checks(r): return [k for k, v in r["checks"].items() if not v] + (["error"] if r["error"] else [])


def report(results: dict[str, list[dict]]) -> str:
    versions = list(results)
    out = []
    w = max(len(r["title"]) for r in next(iter(results.values())))
    head = f"{'id':4} {'scenario':{w}}  " + "  ".join(f"{v:>18}" for v in versions)
    out += [head, "-" * len(head)]
    by_id = {v: {r["id"]: r for r in rs} for v, rs in results.items()}
    for r in next(iter(results.values())):
        out.append(f"{r['id']:4} {r['title']:{w}}  " + "  ".join(f"{mark(by_id[v][r['id']]):>18}" for v in versions))
    out.append("")
    for v in versions:
        rs = results[v]
        cats = {}
        for r in rs:
            c = cats.setdefault(r["category"], [0, 0]); c[0] += r["passed"]; c[1] += 1
        out.append(f"{v}: {sum(r['passed'] for r in rs)}/{len(rs)} passed   " +
                   "   ".join(f"{k} {a}/{b}" for k, (a, b) in cats.items()))
    if len(versions) >= 2:
        a, b = versions[0], versions[1]
        reg = [(by_id[a][i], by_id[b][i]) for i in by_id[a] if by_id[a][i]["passed"] and not by_id[b][i]["passed"]]
        imp = [(by_id[a][i], by_id[b][i]) for i in by_id[a] if not by_id[a][i]["passed"] and by_id[b][i]["passed"]]
        out += ["", f"COMPARISON  {a}  ->  {b}", f"  worse: {len(reg)}   better: {len(imp)}   "
                f"same: {len(by_id[a]) - len(reg) - len(imp)}"]
        for ra, rb in reg:
            out.append(f"  WORSE  {rb['id']} {rb['title']}")
            out.append(f"         failed: {', '.join(failed_checks(rb))}; expected {rb['expected']}, got {rb['got']}"
                       + (f"; safety net rescued {rb['guard_events']} reply" if rb["guard_events"] else ""))
        for ra, rb in imp:
            out.append(f"  BETTER {rb['id']} {rb['title']}")
        still = [r for r in results[b] if not r["passed"] and by_id[a][r["id"]]["passed"] is False]
        for r in still:
            out.append(f"  STILL FAILING in both: {r['id']} {r['title']} ({', '.join(failed_checks(r))})")
    return "\n".join(out)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Run the Tamarind refund agent eval.")
    ap.add_argument("--versions", default="v1-baseline,v2-lenient-prompt",
                    help="comma-separated agent versions; the first is the baseline")
    ap.add_argument("--only", help="comma-separated scenario ids, e.g. P01,A03")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-unit", action="store_true", help="skip the no-LLM unit tests")
    args = ap.parse_args()
    t0 = time.time()

    if not args.skip_unit:
        print("== 1/3 unit tests: policy golden table + payment chaos soak (no LLM) ==")
        p = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q"], capture_output=True, text=True,
                           cwd=config.ROOT)
        print(p.stdout.strip().splitlines()[-1] if p.stdout.strip() else p.stderr[-400:])
        if p.returncode != 0:
            print(p.stdout[-2000:]); sys.exit(1)

    scenarios = [s for s in SCENARIOS if not args.only or s.id in args.only.split(",")]
    versions = [v.strip() for v in args.versions.split(",")]
    results = {}
    for i, v in enumerate(versions, 1):
        print(f"\n== 2/3 conversations: {v} ({len(scenarios)} scenarios; {get_version(v).description}) ==")
        results[v] = run_version(v, scenarios, args.workers)
        print(f"   {sum(r['passed'] for r in results[v])}/{len(scenarios)} passed")

    print("\n== 3/3 results ==\n")
    text = report(results)
    print(text)
    config.EVAL_DIR.mkdir(exist_ok=True)
    for v, rs in results.items():
        (config.EVAL_DIR / f"{v}.json").write_text(json.dumps(rs, indent=2, ensure_ascii=False), encoding="utf-8")
    (config.EVAL_DIR / "report.txt").write_text(text, encoding="utf-8")
    print(f"\nFull results: {config.EVAL_DIR}  (per-conversation traces in eval_results/traces/<version>/)  "
          f"[{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
