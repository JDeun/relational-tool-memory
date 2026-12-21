"""R6531. Hindsight ceiling for scheduling checks with the same source and cost."""

import numpy as np
import rtm_repair_equivariant_value as run

score = run.score
rank = run.check
PINS = run.PINS
io = run.io
DEST = score.data.file(6531, "oracle")
HEADS = (*run.ARMS, score.policy.HEADS.index("routeHalf"))


def ceiling(on, edge, source, cost, inspect):
    # Conditional on observed signs, either source was flipped with probability
    # 0.2. With balanced signs its true direction is found at the XOR index.
    raw = 0.61375 + 0.21375 * 0.6 * edge * on
    gain = np.zeros_like(raw)
    for j, flip in enumerate(run.damage.policy.FLIPS):
        k = np.arange(4) ^ flip
        raw += 0.21375 * 0.2 * edge[..., k] * on
        gain += 0.21375 * 0.2 * edge[..., k] * (on[..., k] - on) * source[..., j]
    p = rank.top(gain, cost)

    def average(x):
        return x.mean((-4, -2, -1))

    scored = average(raw + gain * inspect.sum(-1))
    upper = average(raw + gain * p)
    if np.any(scored > upper + 1e-12):
        raise ArithmeticError("Infeasible gain")
    return scored, upper, average(raw)


def report():
    _, z, sign, c = score.inputs()
    y = io.load(score.DEST, PINS[6520])
    x = io.load(rank.DEST, PINS[6528])
    data = io.load(run.DEST, PINS[6529])
    v = io.load(score.sample.source.previous.score.channel.DEST, PINS[6412])
    xy = v["part"][z["eval"]].sum(-1)
    q = io.load(score.policy.DEST, PINS[6519])["prob"][
        :, score.policy.routed.GATES.index("routeHalf")
    ]
    edge = np.where(y["topic"][:, None, None, None] == 0, c[..., 0], -c[..., 1])
    upper = np.empty((2, 2, len(HEADS), 2))
    no_check = np.empty_like(upper)
    gap = np.empty((2, 3, 2, len(HEADS), 2))
    for m in range(2):
        source = rank.proxy(q[m], xy)[2]
        if (x["inspect"][m] * (~source)).any():
            raise ValueError("Wrong source")
        for s, h in np.ndindex(2, len(HEADS)):
            a = HEADS[h]
            measured, cap, base = ceiling(
                sign[m, s, a], edge, source, x["cost"][m, 0], x["inspect"][m]
            )
            np.testing.assert_allclose(
                measured, data["values"][m, 2, :, s, a, :, 0], rtol=0, atol=1e-12
            )
            upper[m, s, h] = cap
            no_check[m, s, h] = base
            gap[m, :, s, h] = cap - measured
    return {
        "run": 6531,
        "registration": rank.REG,
        "freeze": score.FREEZE,
        "sources": [
            PINS[i] for i in (6412, 6441, 6513, 6516, 6519, 6520, 6528, 6529, 6530)
        ],
        "heads": HEADS,
        "layout": "40% corruption. No inspection and optimal timing at fixed expected cost by model, seed, action head and population. Gap inserts policy after model. Oracle uses true priority and conditional reward, fixed source and frozen answers. It does not know which realized record is damaged.",
    }, {"upper": upper, "no_check": no_check, "gap": gap}


if __name__ == "__main__":
    io.save(DEST, *report())
