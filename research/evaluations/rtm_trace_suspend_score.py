"""R6064. Evaluate usage, recovery and actual costs on held matched trajectories."""

import numpy as np
import rtm_trace_score as old
import rtm_trace_suspend_plan as plan

feed = plan.feed
PINS = feed.PINS
io = feed.io
DEST = feed.data.data.file(6064, "suspend-score")


def evaluate(v, r):
    c = v["choice"]
    bits, high = old.high_tools()
    pair, rates, loss = old.evaluate(c, r["reject"], r["high"], bits)
    gates = old.compare(pair, rates, tuple(range(1, 16)))
    late = c[..., 16:].mean(-1)
    paired = late[:, :, 4] - late[:, :, 3]
    response = paired.mean(-1)
    err = paired.std(-1, ddof=1) / np.sqrt(feed.N)
    late_cost = loss[..., 16:].mean((-2, -1))
    correct = r["error"][4, :, 16:] < 0.2
    split = np.stack(
        [c[:, :, 4, :, 16:][:, :, mask].mean(-1) for mask in (correct, ~correct)], -1
    )
    # The original stable gate compares against pooled, always and never.
    gates["relation"] = old.compare(pair, rates, (13, 14, 15))["unique"]
    delta, se = gates["delta"], gates["se"]
    safety = (rates[:, 0, :, 2][:, None] <= rates[:, :, :, 2] + 1e-12).all(-1)
    recovery = (
        (response[:, 0] >= 0.20)
        & (response[:, 0] > 2 * err[:, 0])
        & (delta[:, 6].min(1) >= -0.005 - 1e-12)
        & safety[:, 6]
    )
    advantage = (
        (delta[:, 5, 4] >= 0.005)
        & (delta[:, 5, 4] > 2 * se[:, 5, 4])
        & (delta[:, 5, :4].min(1) >= -0.005 - 1e-12)
        & safety[:, 5]
    )
    pred = (response[:, 0] >= 0.20) & (delta[:, 5, 4] > 0)
    altered = (
        (v["revision"][:, 0] < plan.CUT) != (v["revision"][:, 1] < plan.CUT)
    ).sum(-1)
    return {
        "highBits": bits,
        "highStatus": high,
        "pair": pair,
        "rates": rates,
        "cost": pair.mean(-1),
        "loss": loss,
        "share": late.mean(-1),
        "lateCost": late_cost,
        "strongWeak": split,
        "contrast": paired,
        "response": response,
        "responseSE": err,
        "recovery": recovery,
        "dormant": advantage,
        "predicted": pred,
        "changed": altered,
        **gates,
    }


def report():
    v = io.load(plan.DEST, PINS[6063])
    for k, a in plan.report()[1].items():
        np.testing.assert_array_equal(v[k], a)
    records = io.load(feed.data.DEST, PINS[6039])
    for k, a in feed.data.tools.table().items():
        np.testing.assert_array_equal(a, records[k])
    r, _, _ = feed.held(records)
    z = evaluate(v, r)
    return {
        "run": 6064,
        "registration": feed.REG,
        "arms": plan.ARMS,
        "worlds": feed.WORLDS,
        "sources": [PINS[n] for n in (6039, 6063)],
        "layout": "Pair: model, method, world, stream. Share, lateCost over final eight groups. Response: paired change return minus continued loss. Whole-stream costs include 464 inspections. Late costs are rejections and displaced service per group.",
        **{
            key: bool(z[key].all())
            for key in ("recovery", "relation", "unique", "dormant")
        },
    }, {**r, **z}


if __name__ == "__main__":
    io.save(DEST, *report())
