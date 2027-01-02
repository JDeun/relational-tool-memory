"""R6044. Score fixed pre-group decisions with one shared budget per stream."""

import numpy as np
import rtm_dispatch_score as codec
import rtm_trace_plan as plan

data = plan.data
io = plan.io
PINS = plan.PINS
DEST = data.data.file(6044, "trace-score")
REFERENCE = (7, 8, 9)
INTERNAL = (1, 2, 3, 4, 5, 6, *REFERENCE)


def high_tools():
    # A successful loop is safe; a failed loop needs its own sender check.
    bits = np.zeros((2, 4, 2), np.int8)
    status = np.zeros((2, 4, 24), np.int8)
    for f, tool in enumerate(("struct", "datetime")):
        for s in range(4):
            sender, loop = [codec.inspect(tool, s, k) for k in (1, 3)]
            bits[f, s] = sender, loop
            action = 0 if loop else 2 - sender
            status[f, s] = [codec.execute(tool, s, n, action)[0] for n in range(1, 25)]
    if np.any(status):
        raise ValueError("A confirmed conversion is unsafe")
    return bits, status


def evaluate(choice, reject, high, bits):
    highFail = 1 - bits[np.arange(192) // 96, high, 1]
    k = choice.sum(-1)
    h = highFail.sum(-1)
    defer = np.maximum(0, h - (80 - k))
    r = np.where(choice, reject[..., 1], reject[..., 0])
    rejected = r.sum(-1)
    outcomes = (
        np.stack([384 - defer - rejected, rejected, np.zeros_like(k), defer], -1) / 384
    )
    rates = outcomes.mean(-2)
    price = outcomes @ np.array([0.0, 1.0, 2.0, 0.65]) + 464 * 0.06 / 384
    # Charge the opportunity cost of the specific check foregone as K grows.
    prefix = choice.cumsum(-1)
    toll = choice & (h[:, None] + prefix > 80)
    loss = r + 0.65 * toll
    fixed = np.maximum(h - 80, 0) * 0.65 + 464 * 0.06
    np.testing.assert_allclose(price, (loss.sum(-1) + fixed) / 384, atol=1e-12, rtol=0)
    return price, rates, loss


def compare(price, rates, internal=INTERNAL):
    diff = price - price[:, :1]
    delta = diff.mean(-1)
    se = diff.std(-1, ddof=1) / np.sqrt(price.shape[-1])
    passed = (
        (delta[:, :, 0] >= 0.005)
        & (delta[:, :, 0] > 2 * se[:, :, 0])
        & (delta[:, :, 1:] >= -0.005 - 1e-12).all(-1)
        & (rates[..., 2] + 1e-12 >= rates[:, :1, :, 2]).all(-1)
    )
    return {
        "delta": delta,
        "se": se,
        "relation": passed[:, REFERENCE].all(-1),
        "unique": passed[:, internal].all(-1),
    }


def calculate(v, r):
    bits, status = high_tools()
    choice = v["choice"]
    p, rates, loss = evaluate(choice, r["reject"], r["high"], bits)
    strong = r["error"][0] < 0.2
    if not (strong.sum(1) == 12).all():
        raise ValueError("Unbalanced flag values")
    uses = np.stack([choice[:, :, 0, mask].mean(-1) for mask in (strong, ~strong)], -1)
    tail = loss[:, :, 1, :, -6:].mean((-2, -1))
    fees = p.mean(-1)
    forecast = ((fees[:, 8:10, 0] - fees[:, :1, 0]).min(-1) >= 0.005) & (
        uses[:, 0, 0] - uses[:, 0, 1] >= 0.20
    )
    by_time = loss.mean(-2)
    changed = (
        (v["revision"][:, 0] < plan.CUT) != (v["revision"][:, 1] < plan.CUT)
    ).sum(-1)
    return {
        "pair": p,
        "cost": fees,
        "rates": rates,
        "loss": loss,
        "uses": uses,
        "time": by_time,
        "predicted": forecast,
        "later": tail,
        "recency": tail[:, 6] < tail[:, 5],
        "changed": changed,
        "highBits": bits,
        "highStatus": status,
        **compare(p, rates),
    }


def report():
    v = io.load(plan.DEST, PINS[6043])
    for key, a in plan.report()[1].items():
        np.testing.assert_array_equal(a, v[key])
    old = io.load(data.DEST, PINS[6039])
    for key, a in data.tools.table().items():
        np.testing.assert_array_equal(a, old[key])
    r, _, _ = plan.feed.held(old)
    z = calculate(v, r)
    return {
        "run": 6044,
        "registration": data.REG,
        "arms": plan.ARMS,
        "worlds": data.WORLDS,
        "sources": [PINS[n] for n in (6039, 6040, 6043)],
        "relation": bool(z["relation"].all()),
        "unique": bool(z["unique"].all()),
        "layout": "Pair: model, policy, world, stream. Rates: exact, rejected, silent, deferred. Loss: per low group including displaced high-cost inspections. Uses: stable high/low dependence. Later: last six after a change in the predictive flag.",
    }, {**r, **z}


if __name__ == "__main__":
    io.save(DEST, *report())
