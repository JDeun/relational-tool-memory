"""R7958. Separate the probability of changing a value from its net effect."""

import numpy as np
import rtm_repair_memoseparateeffect_policy as p
from rtm_repair_memoseparatecheck_score import RATES, _routes

io, PINS, src = p.io, p.PINS, p.src
LOCK = "c9ea32492a1297ab9fe61a517036977b0923db4e836aa245bddd3dfa75734bb0"
COMMIT = "75bee8ed48ab5f4b84fc65813c9f9e1dbca7c201"
DEST = p.file(7958, "score")


def split(values):
    count, gain, loss = np.moveaxis(values, -1, 0)
    net = gain - loss
    benefit = np.divide(net, count, out=np.zeros_like(net), where=count > 0)
    stats = np.concatenate((values, benefit[..., None]), -1)
    c, r = count[..., 0], count[..., 1]
    a, b = benefit[..., 0], benefit[..., 1]
    terms = np.stack(((c - r) * (a + b) / 2, (a - b) * (c + r) / 2), -1)
    np.testing.assert_allclose(
        terms.sum(-1), net[..., 0] - net[..., 1], rtol=0, atol=1e-12
    )
    return {"stats": stats, "terms": terms}


def evaluate(z, a, x, saved):
    v = z["vote"][..., 0].astype(float)
    enabled = x["eligible"]
    if (
        enabled.shape != (64, 2, 2)
        or enabled.dtype != np.bool_
        or v.shape != (2, 3, 64, 2, 2, 2)
        or not np.isin(v, [-1, 0, 1]).all()
    ):
        raise ValueError("Invalid internal vote or correction mask")
    np.testing.assert_array_equal(enabled[:, 1], enabled[:, 0, ::-1])
    weights, past = _routes(a)
    e, f = RATES.T
    out = np.zeros((2, 64, 2, 5, 3))
    for truth, h, b in np.ndindex(2, 2, 2):
        mass = (e if truth != h else 1 - e) * (f if truth != b else 1 - f) / 2
        old = past[..., h, b, :]
        for slot, pr in enumerate((old, weights.T[None, :, :, None, None, None] - old)):
            weight = np.einsum("mprtos,r->mptos", pr, mass) / len(RATES)
            after = v[..., truth, b] if slot == 0 else v[..., h, truth]
            change = enabled[:, :, slot] & (truth != (h, b)[slot])
            delta = (after - v[..., h, b]) * (0.5 - truth)
            np.testing.assert_array_equal(delta[:, :, ~change], 0)
            out[..., 0] += weight.sum(1) * change[None, :, :, None]
            out[..., 1] += (weight * np.maximum(delta, 0)[..., None]).sum(1)
            out[..., 2] += (weight * np.maximum(-delta, 0)[..., None]).sum(1)
    both = enabled[:, 0].all(-1)
    rows = np.stack(
        [out[:, mask].mean((1, 2)) for mask in (np.ones(64, bool), ~both, both)], 1
    )
    np.testing.assert_allclose(rows[:, 0], rows[:, 1:].mean(1), atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        rows[:, 0, :, 1] - rows[:, 0, :, 2],
        saved["summary"][:, 0, :5] - saved["summary"][:, 0, 5:6],
        rtol=0,
        atol=1e-12,
    )
    if (rows[..., 1] + rows[..., 2] > rows[..., 0] + 1e-12).any():
        raise ValueError("Excess vote change")
    return split(rows)


def report():
    if PINS[7957] != LOCK:
        raise ValueError("Changed observation eligibility")
    return {
        "run": 7958,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7948, 7951, 7957, 7952)],
        "freeze": LOCK,
        "commit": COMMIT,
        "policies": p.parent.NAMES,
        "layout": "Model, group (overall, one collision, both distinguishable), policy, changed return probability C, gross gain G, gross loss L, conditional benefit B. Terms by model and group split primary minus random into change frequency and conditional net benefit.",
    }, evaluate(
        io.load(src.file(7948, "policy"), PINS[7948]),
        io.load(p.parent.DEST, PINS[7951]),
        io.load(p.DEST, LOCK),
        io.load(p.parent.file(7952, "score"), PINS[7952]),
    )


if __name__ == "__main__":
    io.save(DEST, *report())
