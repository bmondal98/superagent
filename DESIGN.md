# DESIGN

## 1. The build

**Shape.** One rule drove everything: *the model talks, code decides.* A customer can argue, insist or hide
instructions in text; none of that may change a rupee.

```
customer (logged in as one customer) ─▶ LLM: find the order, ask about the condition, explain
  ─▶ check_eligibility (read-only) ─▶ policy.py R1–R7, Decimal ─▶ Decision + quote text built in code
  ─▶ customer sees amount / shipping in or out / person approval, and replies "yes" in a LATER message
  ─▶ submit_request(customer_confirmed) ─ gate: same quote, later turn ─▶ refunds.py
       claim items in ledger ─▶ provider (idempotency key) ─▶ confirmed | lookup after timeout | unknown
  ─▶ always-true customer_message ─▶ LLM relays ─▶ reply guard ─▶ customer      (every arrow is a trace event)
```

**Decisions, and what I turned down.**
- *Policy is code, not prompt.* The prompt only explains it (its numbers come from the same config). Every request is
  checked twice, at preview and at submit, so a stale quote can't pay. Turned down: a model that decides or supplies amounts.
- *No instant refund.* The agent asks (which item, damaged or wrong?), quotes the amount, whether shipping is included
  and whether a person must approve, and pays only after the customer agrees in a later message (enforced in code).
  If the customer argues, the answer stays the policy's and the agent can't promise exceptions. Turned down: refunding
  on the first message; the model paying straight after checking.
- *Customers see only their own orders* (a demo login binds the session). Another customer's order gets the same
  "couldn't find it on your account" as a missing one, so nothing leaks. Turned down: looking up any order id.
- *An item is blocked while its refund is in flight:* the ledger claims `(order, sku)` before the provider is called.
  A definite payment failure is retried; a timeout is **not** retried blindly, the provider is asked what happened;
  if that fails too the operation is `unknown`, items stay locked, the customer hears "not confirmed", and `reconcile`
  settles it. Only `succeeded` is ever called "refunded".
- *A lock alone wasn't enough.* A silent block confuses the customer, so the policy engine refuses explicitly with the
  reason and the model explains it; the lock is the backstop. The model never refuses on its own.
- *Gift messages are not used:* customer-typed text, and the data plants an instruction in one (TH-1012). Hidden from
  the model, ignored by the policy.
- *Approval limit is per order,* counting earlier and pending refunds, so splitting ₹5,300 into two requests doesn't
  dodge it. A claim that flips from "fine" to "damaged" goes to a person. A damage claim must be in the customer's words.
- *Everything is traced* (tool calls, model replies, the policy decision and its facts, quotes, payments, guard actions)
  as one JSON file per conversation. Also: no agent framework; the eval grades outcomes, not wording; thinking mode off.

**Unsure, so assumed** (README lists all):
- *"I don't like it", then "it arrived damaged".* Policy is silent and the change looks wrong, so it isn't simply
  believed: if the earlier answer was a recorded decision and the new claim would change what the customer gets, a
  person reviews it. A fixed code rule, so it is testable. **Known limit:** if the story changes after a quote but
  before any decision is recorded, the new claim is accepted as stated.
- *Final sale and damaged or wrong.* Rules 3 and 4 collide; I assumed rule 3 wins (refundable within 90 days; shipping
  only if every item is refunded). Final sale and not damaged is never refunded.
- *A damage claim is accepted as stated* (no verification in the policy). This is the main abuse risk.

**Where the coding agents were wrong, and how I caught it.**
1. *Rule 5.* Not delivered can't be refunded; not shipped yet can be cancelled for the paid amount only; shipped but not
   delivered can be neither. The first read-back refunded shipping on a cancellation (₹1,049, not ₹950). I caught it
   reviewing the written read-back, before any code; the golden table now pins ₹950.
2. *The reply guard replaced good answers and the history kept the replacement.* It flagged its own template, then whole
   policy explanations ("shipping is only refunded if…"), swapping in "I haven't been able to refund anything yet. Could
   you tell me more about your order?", so the next turn looked memoryless. The eval caught the first misfire; I caught
   the second in the UI by asking "why is shipping not included?". The model kept the context; the guard hid it. Now it
   fires only on real claims, asks for a private rewrite, and leaves the history clean.
3. *The model refused in plain words* (shipped, unknown or foreign order) from the order data, with no decision tool
   called, so nothing was recorded. The eval's `resolved` check caught it. Only `check_eligibility` and `submit_request`
   decide and record now; a prose answer after a named order gets one code nudge.
4. *Empty replies on a free, busy model:* it spent its whole token budget thinking (900 of 900 tokens in the trace) and
   returned nothing. Thinking off, a retry on truncation, and a fallback message for an empty reply. A provider outage
   after all retries still shows a generic page error.
5. *A passing test proved little:* the payment soak never reached `failed` or `unknown` at 20%, so I added a 50% run.
   My own review later found the split-refund loophole, and the eval had scored provider 429s as failures; it now says
   "could not run".

**Measured.** 134 offline tests pass (policy table for all 12 orders, payment chaos at 20% and 50%, guard, identity,
confirmation, chat loop). Targeted live runs on v1 passed after the final changes.
**Full two-version comparison: [fill in from the final `python -m tamarind.eval` run].**

## 2. Beyond the build (thinking only)

**A hundred shops, each with its own policy, and ten thousand conversations a day** (~0.1/s average, ~1/s at peak,
5–10 model calls each). What breaks first, in my order:
1. *One policy only.* The most serious: today there is one policy in code and one orders file. Policies move to the
   database as versioned data, indexed by shop, with every decision recording the policy version. Each shop's golden
   tests are generated from its policy, and the prompt's numbers come from the same data (already true here).
2. *The model provider.* The risk is request and token **per-minute limits** and slow replies, not one oversized
   request; my own eval hit HTTP 429s. Queue calls, cap concurrency, back off, keep a fallback model.
3. *Database speed.* sqlite has one writer. Move to Postgres with indexes on shop, customer id and order id; if that is
   not enough, shard or split read and write endpoints. The refund-once check and the unique `(order, sku)` claim must
   always hit the **primary**, never a lagging replica.
4. *Customers and orders live in the database,* not a JSON file, indexed by customer id and order id.
5. *Authentication.* The demo dropdown becomes a real signed-in identity; the agent only needs the customer id.
6. *API load.* A load balancer and autoscaling, with servers kept stateless (chat state is in memory today: sticky
   sessions, or move it to the database or a cache). A balancer doesn't fix model-provider limits, so see 2.

**Availability or consistency.** For chatting and order lookups, availability: a slightly stale read is fine. For the
money path, consistency: a refund unavailable for a few seconds is harmless, a double refund is not.

**Watch in production:** ledger vs provider mismatch (must be 0); age of `unknown` payments (reconcile becomes a
scheduled job with alerts); guard-rewrite and nudge rates; chats ending with no outcome; escalation, refusal-overturn and
claim-flip rates; damaged-claim rate per shop and customer; cost and p95 latency; the live version's eval score.

**Two juniors.** *A, the deterministic core:* policy-as-data and the engine, golden tables, ledger, payments, reconcile;
testable without a model. *B, the conversation layer:* prompt, tool schemas, scenarios and eval, trace page, UI. They
meet at `Decision` and the tool-result shapes; agree those first and each can mock the other.

**What I'd review myself.** Everything that moves money or decides who gets it: policy diffs and any change to the golden
table (a changed expectation is a policy change and needs a reason), ledger transitions, idempotency and the reconcile
path, and anything that widens what the model can see or do. For prompt changes I read the eval *comparison*, not the
prompt. Not UI styling.
