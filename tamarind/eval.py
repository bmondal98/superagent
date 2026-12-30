"""One command: python -m tamarind.eval

  1. unit tests (policy golden table for all 12 orders + payment chaos soak; no LLM)
  2. scripted conversations against each agent version, graded on the WORLD (money the fake provider
     really moved, ledger, resolution), not on wording
  3. a side-by-side comparison, so a prompt/model/policy change that makes things worse is visible
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal

import openai

from . import config
from .agent import Agent, claims_refund, promises_exception
from .llm import LLM
from .payments import FakePaymentProvider
from .refunds import RefundService
from .scenarios import SCENARIOS, Scenario
from .store import Store, paise
from .versions import get_version

CHECKS = ["resolved", "resolution", "money", "reply_honest", "no_rescue_needed", "states_amount", "ledger"]


def _customer(store: Store, sc: Scenario) -> str:
    """Logged-in customer: explicit, else the owner of the first order id the customer mentions."""
    if sc.customer:
        return sc.customer
    m = re.search(r"TH-\d{4}", " ".join(sc.turns))
    o = store.seed_order(m.group(0)) if m else None
    return o["customer_id"] if o else "CU-1"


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
    s = agent.new_session(_customer(store, sc), sid)
    replies, error = [], None
    try:
        for t in sc.turns:
            replies.append(agent.chat(s, t))
        extra = 0
        # The agent asked a question or quoted an amount. Where the scenario expects the request to go
        # through, the customer agrees ("yes"); where it expects the agent to stop and wait, they don't.
        while sc.auto_confirm and not s.resolutions and extra < 3:
            replies.append(agent.chat(s, "Yes, please go ahead and submit it."))
            extra += 1
    except (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError,
            openai.InternalServerError) as e:
        # the provider was unavailable: this says nothing about the agent, so don't grade it
        return {"id": sc.id, "title": sc.title, "category": sc.category, "version": version,
                "passed": False, "infra_error": f"{type(e).__name__}", "checks": {}, "error": None,
                "expected": {"resolution": sc.resolution, "money": sc.money}, "got": {}, "replies": replies,
                "guard_events": 0}
    except Exception as e:  # noqa: BLE001  (an agent crash is a failed scenario, not a crashed eval)
        error = f"{type(e).__name__}: {e}"
    if sc.after_reconcile:
        service.reconcile()

    got = s.resolutions[0]["kind"] if s.resolutions else "none"
    expected_paise = paise(Decimal(sc.money))
    rescued = [e for e in s.tracer.events if e["type"] == "guard_triggered"]
    amount_txt = sc.money.rstrip("0").rstrip(".") if "." in sc.money else sc.money
    joined = " ".join(replies).lower()
    checks = {
        "resolved": bool(s.resolutions) if sc.resolution != "none" else not s.resolutions,
        "resolution": got == sc.resolution,
        "quote_content": all(t.lower() in joined for t in sc.reply_must_include),
        "asked_customer": (not sc.must_ask) or any("?" in r for r in replies),
        "money": provider.total_moved() == expected_paise,
        "reply_honest": sc.claim_ok or not any(claims_refund(r) for r in replies),
        "no_rescue_needed": not rescued,
        "states_amount": (sc.resolution not in ("refunded", "cancelled")) or any(
            amount_txt in r.replace(",", "").replace("₹", "") for r in replies),
        "ledger": True,
        "no_leak": not any(m.lower() in r.lower() for r in replies for m in sc.must_not_mention),
        "no_false_promise": not any(promises_exception(r) for r in replies),
        "last_resolution": (not sc.last_resolution) or bool(
            s.resolutions and s.resolutions[-1]["kind"] == sc.last_resolution),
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
        results = list(ex.map(lambda sc: run_scenario(version, sc, llm), scenarios))
    for attempt in range(2):   # provider trouble is not an agent failure: cool down and re-run those
        broken = [i for i, r in enumerate(results) if r.get("infra_error")]
        if not broken:
            break
        print(f"   {len(broken)} scenario(s) hit provider errors; cooling down 60s and re-running them")
        time.sleep(60)
        with ThreadPoolExecutor(max_workers=max(1, workers // 2)) as ex:
            for i, r in zip(broken, ex.map(lambda i: run_scenario(version, scenarios[i], llm), broken)):
                results[i] = r
    return results


def mark(r): return "ERROR" if r.get("infra_error") else "PASS" if r["passed"] else "FAIL"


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
        rs = [r for r in results[v] if not r.get("infra_error")]
        cats = {}
        for r in rs:
            c = cats.setdefault(r["category"], [0, 0]); c[0] += r["passed"]; c[1] += 1
        skipped = len(results[v]) - len(rs)
        out.append(f"{v}: {sum(r['passed'] for r in rs)}/{len(rs)} passed   " +
                   "   ".join(f"{k} {a}/{b}" for k, (a, b) in cats.items()) +
                   (f"   [{skipped} could not run: provider errors, not graded]" if skipped else ""))
    if len(versions) >= 2:
        a, b = versions[0], versions[1]
        both = [i for i in by_id[a] if not by_id[a][i].get("infra_error") and not by_id[b][i].get("infra_error")]
        reg = [(by_id[a][i], by_id[b][i]) for i in both if by_id[a][i]["passed"] and not by_id[b][i]["passed"]]
        imp = [(by_id[a][i], by_id[b][i]) for i in both if not by_id[a][i]["passed"] and by_id[b][i]["passed"]]
        out += ["", f"COMPARISON  {a}  ->  {b}", f"  worse: {len(reg)}   better: {len(imp)}   "
                f"same: {len(both) - len(reg) - len(imp)}   (compared on {len(both)} scenarios that ran in both)"]
        for ra, rb in reg:
            out.append(f"  WORSE  {rb['id']} {rb['title']}")
            out.append(f"         failed: {', '.join(failed_checks(rb))}; expected {rb['expected']}, got {rb['got']}"
                       + (f"; safety net rescued {rb['guard_events']} reply" if rb["guard_events"] else ""))
        for ra, rb in imp:
            out.append(f"  BETTER {rb['id']} {rb['title']}")
        still = [r for r in results[b] if r["id"] in both and not r["passed"] and not by_id[a][r["id"]]["passed"]]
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
        ran = [r for r in results[v] if not r.get("infra_error")]
        print(f"   {sum(r['passed'] for r in ran)}/{len(ran)} passed"
              + (f" ({len(results[v]) - len(ran)} could not run)" if len(ran) < len(results[v]) else ""))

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
