"""R6050. Compare retirement, return and ordinary transfer on paired independent streams."""

import numpy as np
import rtm_trace_retire_plan as plan
import rtm_trace_score as old

feed = plan.feed
io = feed.io
PINS = feed.PINS
DEST = feed.data.data.file(6050, "retire-score")


def check(delta, se, share, rates):
    earlier = delta[:, 14]
    saving = earlier[:, 3]
    stop = share[:, 14, 3] - share[:, 0, 3]
    resume = share[:, 0, 4] - share[:, 0, 3]
    predicted = (saving >= 0.005) & (stop >= 0.20) & (resume >= 0.20)
    keep = (
        predicted
        & (saving > 2 * se[:, 14, 3])
        & (earlier[:, [0, 1, 2, 4]].min(-1) >= -0.005 - 1e-12)
        & (rates[:, 0, :, 2] <= rates[:, 14, :, 2] + 1e-12).all(-1)
    )
    return {"predicted": predicted, "improved": keep, "stop": stop, "resume": resume}


def calculate(v, r):
    bits, status = old.high_tools()
    c = v["choice"]
    pair, rates, loss = old.evaluate(c, r["reject"], r["high"], bits)
    gates = old.compare(pair, rates, (*old.INTERNAL, 12))
    tail = c[..., 16:].mean((-1, -2))
    last = c[:, :, 4, :, 16:]
    good = r["error"][4, :, 16:] < 0.2
    freq = np.stack([last[:, :, mask].mean(-1) for mask in (good, ~good)], -1)
    change = check(gates["delta"], gates["se"], tail, rates)
    altered = (
        (v["revision"][:, 0] < plan.CUT) != (v["revision"][:, 1] < plan.CUT)
    ).sum(-1)
    return {
        "pair": pair,
        "rates": rates,
        "loss": loss,
        "cost": pair.mean(-1),
        "changed": altered,
        "tail": tail,
        "freq": freq,
        "lateCost": loss[:, :, 4, :, 16:].mean((-1, -2)),
        "highBits": bits,
        "highStatus": status,
        **gates,
        **change,
    }


def report():
    v = io.load(plan.DEST, PINS[6049])
    for k, a in plan.report()[1].items():
        np.testing.assert_array_equal(v[k], a)
    base = io.load(feed.data.DEST, PINS[6039])
    for k, a in feed.data.tools.table().items():
        np.testing.assert_array_equal(base[k], a)
    r, _, _ = feed.held(base)
    z = calculate(v, r)
    return {
        "run": 6050,
        "registration": feed.REG,
        "sources": [PINS[n] for n in (6039, 6046, 6049)],
        "arms": plan.ARMS,
        "worlds": feed.WORLDS,
        "improved": bool(z["improved"].all()),
        "relation": bool(z["relation"].all()),
        "unique": bool(z["unique"].all()),
        "layout": "Pair: model, arm, condition, stream. Tail is last-eight share rate in each condition. Freq splits return window by strong/weak. Late cost: mean group rejections plus displaced check cost on return.",
    }, {**r, **z}


if __name__ == "__main__":
    io.save(DEST, *report())
