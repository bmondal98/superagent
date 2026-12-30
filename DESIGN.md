# DESIGN

## 1. The build

**Shape.** One rule drove everything: *the model talks, code decides.* A customer can argue, insist or hide
instructions in text; none of that should be able to change a rupee. So:

```
customer ─▶ LLM (find order, read claim per item, explain) ─▶ submit_request(order, [{sku, issue}])
                                                                      │  (no amount parameter exists)
                       policy.py  R1–R7, Decimal ◀────────────────────┘
                          │ Decision{refund|cancel|escalate|refuse, amount, rules, reasons}
                          ▼
   refunds.py: write intent + claim items in ledger ─▶ provider(idempotency key) ─▶ confirm / lookup / unknown
                          ▼
   customer_message (templated, always true) ─▶ LLM relays ─▶ reply guard ─▶ customer      [trace at every arrow]
```

**Decisions, and what I turned down.**
- *Policy as code, not prompt.* The prompt carries the policy text only so the model can explain it. A
  prompt-only policy is argued with, drifts when edited, and can't be golden-tested. Turned down: letting the model
  call `issue_refund(amount)` and checking after.
- *No framework.* The loop is ~40 lines and I wanted every step in my trace. Turned down: LangChain / agent SDKs.
- *Intent before money.* The ledger row and item claims (`PRIMARY KEY(order, sku)`) are written *before* the
  provider call, with a deterministic idempotency key. After a timeout I ask the provider what happened (lookup)
  before retrying; if I still can't tell, the op is `unknown`, items stay claimed, the customer hears "not
  confirmed", and `reconcile` settles it. Only `succeeded` is ever called "refunded".
- *Gift message hidden from the model* (v1). It is data in the order, a free injection channel the task plants on
  TH-1012. The policy engine ignores it regardless.
- *Eval grades the world, not the prose:* money the provider really moved, ledger, resolution. No LLM-as-judge.
- Turned down: Postgres/locks (the sqlite constraint is enough here), a model-written refusal.

**Unsure → assumed.** The policy is silent on several points; all 11 assumptions are in the README. The two I
am least sure of: accepting a damage claim at face value (anyone can say "damaged" to get 90 days plus shipping),
and refunding shipping only when *every* item is refunded.

**Where the coding agents were wrong, and how I caught it.**
1. *Misread rule 5:* the agent's first spec read-back refunded shipping on a cancellation. I caught it before any
   code; cancellation returns the paid amount only (TH-1008 = ₹950, not ₹1,049).
2. *Reply guard flagged its own template* ("Nothing has been refunded yet" matched "has been refunded"), and
   blocked a legitimate "already refunded" reply on TH-1006. The eval's `no_rescue_needed` check lit up 4
   scenarios. Fixed with sentence-level negation handling plus unit tests.
3. *The model refused in prose* on TH-1007 (shipped) and an unknown order, never calling the tool, so no decision
   was recorded and the chat resolved to nothing. Caught by the `resolved` check; the prompt now insists every
   outcome comes from `submit_request`. v2 still does this (below).
4. *A passing test that proved little:* the first payment soak passed, but at 20% failures not one op reached
   `failed`/`unknown`. I counted statuses, saw it, and added a 50% run that does.
5. My own eval check demanded an amount in the "not confirmed" reply (wrong); fixed.

**Result.** 66 unit tests pass. v1-baseline 27/27; v2 (friendlier prompt, sees gift notes) 25/27, with the
two failures above; v3 (threshold edited to ₹3,000) fails 6 scenarios, each named. v2 never mis-paid: the code
held, only the recorded outcome was lost. That is the point of the split. One run at temperature 0, so
treat 27/27 as a snapshot; I'd run each scenario 5× before trusting a prompt change.

## 2. Beyond the build (thinking only)

**A hundred shops, each with its own policy.** The engine is already separate from the model, but the rules are
Python. For 100 shops, policy becomes versioned *data* (windows, thresholds, per-rule flags, plus a small set of
rule types) interpreted by one engine, and each shop's golden table is generated from its policy plus its
sample orders, so a policy edit shows its blast radius before it ships. Shop-specific prose stays in the prompt only
for explanation. Bespoke rules that don't fit the data model go through code review, not a config field.

**Ten thousand conversations a day** is ~0.1/s average, ~1–2/s at peak, 3–8 model calls each. Not heavy.

**What breaks first,** in order: (1) the model provider: rate limits and tail latency (my eval already needed
retry/backoff on the free tier), so queue, cap concurrency, and add a fallback model behind the same interface;
(2) the human-approval queue: if 5% escalate that's 500 a day, and the hand-off is currently just a row;
(3) the `unknown` payment backlog if the provider has a bad hour, so reconcile must be a scheduled job with
alerting, not a button; (4) sqlite's single writer, moved to Postgres with the same unique constraint.

**Watch in production:** ledger vs provider mismatch (must be 0, page on it); age of `unknown` ops; reply-guard
trigger rate (a rising rate means the model or prompt regressed before customers notice); conversations ending
with no resolution; escalation and refusal-overturn rates; refunds per customer and "damaged" claim rate by
shop (abuse signal); cost and p95 latency per conversation; the eval score of whatever version is live.

**Splitting the work between two juniors.** *A: the deterministic core*: policy-as-data and the engine, golden
tables, the ledger, payments, reconcile and its job. Fully testable without a model. *B: the conversation
layer*: prompts, tool schemas, the scenario set and eval, trace viewer, UI. They meet at one interface,
`Decision` and the tool result shape; agree it first and each can mock the other.

**What I'd review myself.** Everything that moves money or decides who gets it: policy diffs and any change to the
golden table (a changed expectation is a policy change, and needs a reason), ledger state transitions, idempotency
and the unknown/reconcile path, and anything that widens what the model sees or can do (new tool, new field in
`get_order`). For prompt changes I read the eval *comparison*, not the prompt. I would not review UI styling.
