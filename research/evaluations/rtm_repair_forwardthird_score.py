"""R7382. Equal extra calls, concentrated in four randomly chosen pairs."""

from math import comb

import numpy as np
import rtm_repair_forwardsource_score as old
import rtm_repair_forwardthird_policy as p

io, PINS, src = p.io, p.PINS, p.src
LOCK = "c96a64bb706a907bb30d4c3f32bdd16a9f7395623df56e4f940f6afb2890a836"
COMMIT = "484d7fca3f0380f219d20760fd8b89af9c3121a4"
DEST = p.file(7382, "score")
EPS = 1e-12


def select(f):
    # Two different inputs agree on their latent rule only on diagonal response pairs.
    if not np.array_equal(
        f["same"], np.broadcast_to(np.eye(2, dtype=bool), (16, 2, 2))
    ):
        raise ValueError("Additional inputs failed to separate both candidate rules")
    r = f["rates"]
    source = np.zeros_like(r)
    for i, n in enumerate((3, 4)):
        for k in range(n + 1):
            source += 0.5 * comb(n, k) * r**k * (1 - r) ** (n - k) * f["decision"][i, k]
    return source


def gates(groups, source, passed):
    diff = groups[..., 3, None] - groups[..., [0, 1, 2, 4, 5]]
    avg = diff.mean((2, 3))
    omit = (8 * avg[:, :, None] - diff.mean(2)) / 7
    valid = (
        (avg >= np.array([0.01, 0.01, 0.01, 0.01, 0.03]) - EPS)
        & (omit.min(2) > EPS)
        & passed[:, None, None]
    )
    accuracy = (1 - source[:, 0] + source[:, 1]) / 2
    return {
        "accuracy": accuracy,
        "gaps": avg,
        "priority": valid[..., :3].all(-1) & (accuracy >= 0.55 - EPS),
        "internal": valid[..., 3:].all(-1),
    }


def evaluate(index, truth, z, f):
    source = select(f)
    scores, disabled = old.local(index, truth, z)
    a, b = np.moveaxis(scores, 3, 0)
    reg = a[:, None] + source[None, :, :, None, None] * (b - a)[:, None]
    groups = np.stack(
        np.broadcast_arrays(
            a[:, None, ..., 0],
            b[:, None, ..., 0],
            0.5 * (a + b)[:, None, ..., 0],
            reg[..., 0],
            reg[..., 1],
            disabled[:, None, None, :],
        ),
        -1,
    )
    return {"groups": groups, "source": source, **gates(groups, source, z["passed"])}


def inputs():
    if LOCK != PINS[7381]:
        raise ValueError("Changed third inspection policy")
    d, z = p.inputs()
    return d["index"], d["truth"], z, io.load(p.DEST, LOCK)


def report():
    return {
        "run": 7382,
        "registration": p.REG,
        "sources": [PINS[7369], PINS[7378], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Groups model × copy switch coupling × environment × operation × method. Methods keep, follow, diffuse equal mixture, concentrated internal, concentrated direct, inactive. Source = probability choose follow. Accuracy identifies the more reliable source.",
    }, evaluate(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
