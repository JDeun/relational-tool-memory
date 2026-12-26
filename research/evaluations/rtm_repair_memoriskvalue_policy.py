"""R7750. Predict the benefit of a fresh response using earlier panels only."""

import numpy as np
import rtm_repair_memocontext_data as src
from rtm_repair_memoallocation_policy import pairs
from rtm_repair_memodisplay_score import target

io, PINS = src.io, src.PINS
REG = "e17de215f91fbf1b3ef1548ae40fa34f4ebe84bf"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoriskvalue-{label}.json"


DEST = file(7750, "policy")
RISK = np.array([[25, 25], [20, 30], [15, 35], [10, 40], [5, 45]])


def inputs():
    return tuple(
        io.load(p.file(n, "policy"), PINS[n])
        for p, n in ((src.previous.previous, 7707), (src.previous, 7722), (src, 7740))
    )


def margin(d, reader=0):
    a = abs(d["margins"][..., [reader, 11, 12]].astype(float))
    if a.shape != (2, 4, 1024, 3) or not np.isfinite(a).all():
        raise ValueError("Invalid confidence")
    return a


def votes(d, reader=0):
    v = d["vote"][..., [reader, 11, 12]]
    if v.shape != (2, 4, 1024, 3) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Incorrect decisions")
    return v


def fit(a, b):
    def extract(d, reader):
        v = votes(d, reader)
        gain = (v - v[:, np.arange(4) ^ 2]) * target()[None, :, :, None] * 0.5
        return margin(d, reader).reshape(2, -1, 3), gain.reshape(2, -1, 3)

    xs, ys = zip(extract(a, 15), extract(b, 0), strict=True)
    x, y = np.concatenate(xs, 1), np.concatenate(ys, 1)
    bounds = np.quantile(x, [0.25, 0.5, 0.75], axis=1, method="midpoint").transpose(
        1, 2, 0
    )
    bucket = (x[..., None] >= bounds[:, None]).sum(-1)
    masks = bucket[..., None] == np.arange(4)
    values = ((masks * y[..., None]).sum(1) + 128 * y.mean(1)[..., None]) / (
        masks.sum(1) + 128
    )
    return bounds, values


def priority(confidence, values, risk):
    odds = np.asarray(risk)[:, None, None, None]
    raw = [confidence, odds, values, odds * values]

    def compare(t):
        return np.sign(t[0] - t[1]).astype(np.int8)

    return np.stack(np.broadcast_arrays(0, *(compare(x) for x in raw)), -1).astype(
        np.int8
    )


def policy(first, second, test):
    bounds, values = fit(first, second)
    rows, worlds = pairs()
    raw = margin(test).transpose(1, 2, 0, 3)[worlds, rows].transpose(1, 0, 2, 3)
    bin_id = (raw[..., None] >= bounds).sum(-1)
    m, reader = np.indices((2, 3))
    effect = values[m, reader, bin_id]
    orders = np.stack(
        [[priority(raw, effect, r) for r in (risk, risk[::-1])] for risk in RISK]
    )
    return {"orders": orders, "bounds": bounds, "values": values, "risk": RISK}


def report():
    return {
        "run": 7750,
        "registration": REG,
        "sources": [PINS[n] for n in (7707, 7722, 7740)],
        "layout": "Exploratory unequal risks. Both placements per risk pair. For each request pair, backbone and reader, choose by random, margin, risk, learned benefit when wrong, and risk times that benefit. No target votes from R7740.",
    }, policy(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
