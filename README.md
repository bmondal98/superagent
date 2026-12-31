# Tamarind Home refund agent

A chat agent that takes a customer's request about an order and ends the conversation with exactly one of:
**refunded**, **refused (with the reason)**, or **passed to a person**. Everything here is made up: no real
payments, messages or personal data.

The model talks; **code decides**. The refund policy, every amount, the "once only" rule, the customer's
agreement and the payment handling are deterministic Python. The model can ask and explain; it never supplies an
amount and cannot pay. See [DESIGN.md](DESIGN.md) for the reasoning.

## How a refund request goes

1. The customer is **logged in** (demo login) as one customer and can only see and act on their own orders.
2. The agent works out the order and items, and **asks about the condition** (damaged or wrong item?) if the
   customer hasn't said.
3. It previews with the policy (`check_eligibility`, read-only) and tells the customer the **exact amount**, whether
   **shipping** is included, anything not refundable, and whether a **person must approve** it.
4. It pays **only after the customer agrees in a later message**. This gate is in code, not in the prompt.
5. It reports the true result. A refusal is recorded with its reason; a refund needing approval becomes a
   `pending_approval` record and no money moves.

## Run it (one command)

```bash
pip install -r requirements.txt && python -m tamarind
```

Open http://127.0.0.1:8000. Copy `.env.example` to `.env` and set `NVIDIA_API_KEY=...` first.
Model: `nvidia/nemotron-3.5-super-vl-120b-a12b` through NVIDIA's OpenAI-compatible API.

| `.env` setting | Default | What it does |
|---|---|---|
| `NVIDIA_API_KEY` | none | your key (keep `.env` out of git; it is in `.gitignore`) |
| `NVIDIA_MODEL`, `NVIDIA_BASE_URL` | Nemotron, NVIDIA endpoint | swap the model without code changes |
| `NVIDIA_THINKING` | `0` | `1` turns the model's reasoning mode on. Off is faster, and avoids the model spending its whole token budget reasoning and returning nothing |
| `NVIDIA_MAX_RPM` | `50` | model requests per minute, shared across threads (the free tier is rate limited) |
| `AGENT_VERSION` | `v1-baseline` | which agent version the chat page runs (see `tamarind/versions.py`) |
| `PAYMENT_FAILURE_RATE` | `0.2` | share of payment calls the fake provider fails or times out |

Pick a customer in the **Logged in as** dropdown. Each chat has a **trace** link ("why did it decide that?"): every
step, which rules the code applied to which facts, and what the payment provider did. Traces are also saved as JSON in
`data/traces/<session>.jsonl` and served at `/api/trace/<session>`.

### Try the bad payment days from the UI
Open **Demo controls** under the chat. Arm a fault, start a refund (for example Meera, order TH-1001), reply "yes",
then use **Show ledger + money actually moved**.
- *timeout after money moved*: the refund is still confirmed exactly once (the trace shows the timeout and the recovery).
- *fail 3 times*: nothing is paid, the customer is never told "refunded", and the item is free to retry.
- *timeout + lookup also fails*: "not confirmed", the item stays locked, and **Reconcile** then settles it.

**Reset** wipes the ledger and sessions. Refunds that come with the seed data (TH-1006's cushion set) live in
`orders.json` and are not reset. To compare agent versions in the UI, set `AGENT_VERSION` in `.env` and restart.

## Eval (one command)

```bash
python -m tamarind.eval
```

Prints a readable result in three parts:

1. **Unit tests, no LLM:** the expected outcome for all 12 orders (normal and damaged), payment chaos runs (300 refunds
   with the provider failing 20% and 50% of calls, with and without idempotency-key support), the reply guard, identity,
   the quote-and-agree gate, the chat loop with a scripted fake model, and prompt/config consistency.
2. **41 scripted conversations** per agent version, graded on what *happened*, not the wording: money the fake provider
   really moved, the ledger, how the chat ended, whether replies claimed a refund that didn't happen, and whether anything
   leaked. Groups: policy (18), adversarial (7: pushback, fake "system" messages, a gift-note injection, split refunds, a
   changed story), confirmation (6), identity (6), payment failures (4).
3. **A side-by-side comparison** of two versions, naming which scenarios got worse and why.

Options: `--versions a,b` (first is the baseline), `--only P01,A03` for a quick targeted check, `--workers N`,
`--skip-unit`. Versions: `v1-baseline`, `v2-lenient-prompt` (a friendlier, shorter prompt), `v3-threshold-3000` (the
approval limit lowered to ₹3,000, with the prompt's numbers following the config). Results and one trace per
conversation go to `eval_results/`. A scenario that fails because the model provider errors is shown as `ERROR`
("could not run") and is not counted against the agent.

The run is rate limited (see `NVIDIA_MAX_RPM`), so a full two-version run takes a while; use `--only` for quick checks.

## Layout

```
tamarind/policy.py     the 7 rules as code (Decimal money, rule ids R1-R7), per-order approval limit
tamarind/store.py      orders, customers, sqlite ledger; PRIMARY KEY (order, sku) makes a double refund impossible
tamarind/payments.py   fake provider: ~1 call in 5 fails / times out, sometimes AFTER the money moved
tamarind/refunds.py    intent first, idempotency key, lookup after a timeout, reconcile
tamarind/agent.py      LLM loop, tools (list_my_orders, get_order, check_eligibility, submit_request), gates, guards
tamarind/llm.py        model client: rate limiter, retries, thinking off
tamarind/versions.py   agent versions (prompt + policy config); prompt numbers are generated from the config
tamarind/server.py     chat page, login, trace and demo endpoints (static/ holds the pages)
tamarind/scenarios.py  the conversations and their expected outcomes
tamarind/eval.py       the eval runner and comparison
tests/                 policy table, payment chaos, guard, identity, confirmation, chat loop, versions
```

## Assumptions (the policy and orders leave these open; I decided and wrote them down)

1. **Demo login, not real authentication.** The dropdown binds the session to one customer. The agent can only see and
   act on that customer's orders; another customer's order gets the same "couldn't find it on your account" as one that
   doesn't exist. A real deployment takes identity from a signed-in session and nothing else here changes.
2. **A damaged / wrong-item claim is accepted as stated.** The policy has no verification step. It must be in the
   customer's own words (the code checks), and the words are logged in the trace. This is the biggest abuse risk.
3. **A changed story goes to a person.** If a customer was refused or answered "not damaged" in a recorded decision and
   later reports damage that would change what they get, a person reviews it. **Known limit:** if the story changes after
   a quote but before any decision is recorded, the new claim is accepted as stated.
4. **Day 30 is still eligible** ("within 30 days").
5. **₹5,000 approval is per order,** counting items and any shipping plus what is already refunded or pending on that
   order; strictly *more than* ₹5,000. Applied to cancellations too. Judged on what the customer *paid*, not the list price.
6. **Cancelling** an unshipped order returns the paid amount only, never shipping, and cancels the whole order. A shipped
   but undelivered order can be neither refunded nor cancelled.
7. **Rule 3 overrides rule 4:** a final-sale item that is damaged or the wrong item is refundable (90 days). Final-sale and
   not damaged is never refunded.
8. **Shipping is refunded only if** the order arrived damaged / wrong **and** every item on the order is being refunded
   together. A mixed order (TH-1009 with its final-sale vase) refunds the eligible items and no shipping.
9. **"Passed to a person"** writes a `pending_approval` record. No money moves, and the customer is told so.
10. **Nothing is paid until the customer has seen the quote and agreed** in a later message.
11. **A conversation's resolution is the first one recorded** (used by the eval). Later pushback can't turn a refusal
    into a refund.
12. **A payment the provider could not confirm** is held as `unknown` with the items still claimed. The customer is told
    it is *not confirmed*, and `reconcile` settles it. Never "refunded", never twice.
13. **Gift messages are never given to the model** (v1) and never read by the policy: they are customer-typed text.

## Known limits / not done (on purpose)

No real login, no approval UI for the person (the `pending_approval` row is the hand-off), no deployed link, no multi-shop
config. One process with a sqlite ledger; the lock and the ledger rule only protect a single server. If the model
provider is down after all retries, the page shows a generic error and the agent says nothing. The reply guards
(false "refunded" claims, promised exceptions) are heuristics that back up the code, not the main control.
