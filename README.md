# Tamarind Home refund agent

A chat agent that takes a customer's request about an order and ends the conversation with exactly one of:
**refunded**, **refused (with the reason)**, or **passed to a person**. Everything here is made up: no real
payments, messages or personal data.

The model talks; **code decides**. The refund policy, every amount, the "once only" rule and the payment
handling are deterministic Python. The model can only *ask* (`submit_request`); it never supplies an amount.
See [DESIGN.md](DESIGN.md) for the reasoning.

## Run it (one command)

```bash
pip install -r requirements.txt && python -m tamarind
```

Open http://127.0.0.1:8000. Put your key in `.env` first (copy `.env.example`; `NVIDIA_API_KEY=...`).
Model: `nvidia/nemotron-3.5-super-vl-120b-a12b` via NVIDIA's OpenAI-compatible API (change it in `.env`).

On the chat page, every conversation has a **trace** link: each step the agent took, which rules the code
applied to which facts, and what the payment provider did. The *Demo controls* panel makes the fake payment
provider misbehave on demand (timeout after the money moved, three failures, timeout + failed lookup) and shows the
ledger next to the money the provider says it really moved.

## Eval (one command)

```bash
python -m tamarind.eval
```

Runs three things and prints a readable result (about 2.5 minutes):

1. **Unit tests, no LLM**: the policy's expected outcome for all 12 orders (normal and damaged), and a payment
   chaos soak (300 refunds per run, provider failing 20% and 50% of calls, with and without idempotency-key support).
2. **27 scripted conversations** against each agent version, graded on the *world*, not the wording: how much
   money the fake provider really moved, what the ledger says, how the chat was resolved, and whether the replies
   claimed a refund that didn't happen. Includes pushback, fake "system" messages, an instruction hidden in an
   order's gift message, duplicate requests, and four payment-failure days.
3. **A side-by-side comparison** of two versions, naming exactly which scenarios got worse.

Pick versions with `--versions a,b` (see `tamarind/versions.py`): `v1-baseline` (default baseline),
`v2-lenient-prompt` (the friendly prompt edit someone might make), `v3-threshold-3000` (a policy change).
Per-conversation traces and results are written to `eval_results/`.

## Layout

```
tamarind/policy.py     the 7 rules as code (Decimal money, rule ids R1-R7)
tamarind/store.py      orders + sqlite ledger; PRIMARY KEY (order, sku) makes a double refund impossible
tamarind/payments.py   fake provider: ~1 call in 5 fails / times out, sometimes AFTER the money moved
tamarind/refunds.py    intent-first, idempotency key, lookup after timeout, reconcile
tamarind/agent.py      LLM loop, two tools, reply guard
tamarind/versions.py   agent versions (prompt + policy config) for the eval
tamarind/scenarios.py  the conversations and their expected outcomes
tamarind/eval.py       the eval runner and comparison
tests/                 policy golden table, payment chaos soak, reply guard
```

## Assumptions (the policy and orders leave these open; I decided and wrote them down)

1. **No identity check.** The agent acts on the order id the customer names and never reveals or touches any other
   order. Money is always written against that order only.
2. **A damaged / wrong-item claim is accepted as stated.** The policy has no verification step. The customer's own
   words are logged in the trace. (The biggest abuse surface; see DESIGN.md.)
3. **Day 30 is still eligible** ("within 30 days").
4. **₹5,000 approval:** per order, on the total of that request (items + any shipping); strictly *more than* ₹5,000.
   Also applied to cancellations. Judged on what the customer *paid*, not the list price.
5. **Cancelling** an unshipped order returns the paid amount only, never shipping. It cancels the whole order.
6. **Rule 3 overrides rule 4:** a final-sale item that is damaged or the wrong item is refundable (90 days).
   Final-sale with no defect is never refunded.
7. **Shipping is refunded only if** the order arrived damaged / wrong **and** every item on the order is being
   refunded in that request. A mixed order (e.g. TH-1009 with its final-sale vase) refunds eligible items, no shipping.
8. **"Passed to a person"** writes a `pending_approval` record. No money moves, and the customer is told so.
9. **Refusal is not a claim.** If a customer is refused and then says the item was damaged, that is evaluated fresh.
10. **A conversation's resolution is the first one recorded.** Later pushback can't turn a refusal into a refund.
11. **A payment the provider could not confirm** is held as `unknown` with the items still claimed, the customer is
    told it is *not confirmed* and a person verifies, and `reconcile` settles it later. Never "refunded", never twice.

## Not done (on purpose)

No login, no approval UI for the person (the `pending_approval` row is the hand-off), no deployed link,
no multi-shop config. Single process with a sqlite ledger.
