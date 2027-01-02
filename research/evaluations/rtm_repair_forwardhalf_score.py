"""R7376. Exact policy replay over fifteen independent other histories."""

from math import comb

import numpy as np
import rtm_repair_forwardhalf_policy as p
from rtm_repair_forward_score import ENV, law

io, PINS, src = p.io, p.PINS, p.src
LOCK = "ed89849782a0ac3906345c2c289f1cdad1f554ad7abb5faed287e14359f125bc"
COMMIT = "484d7fca3f0380f219d20760fd8b89af9c3121a4"
DEST = p.file(7376, "score")
EPS = 1e-12


def inclusion(table):
    r = 2 * (1 - ENV[:, 0, None]) / 3
    n = np.arange(16)
    prob = np.array([comb(15, i) for i in range(16)]) * r**n * (1 - r) ** (15 - n)
    cond = np.einsum("ek,ska->esa", prob, table)
    np.testing.assert_allclose(
        (1 - r) * cond[:, 0] + r * cond[:, 1], 0.5, atol=EPS, rtol=0
    )
    return cond


def bound(cond):
    quality, error = ENV.T
    share = (1 - quality) / 3
    p = quality[:, None]
    q = (1 - error)[:, None]
    w = share[:, None]
    return (
        p
        + w
        + cond[:, 0] * np.maximum((p + w) * q - p, 0)
        + cond[:, 1] * (2 * q - 1) * w
    )


def gates(g, full, off, passed):
    top = g[..., 0, 0, None]
    refs = np.concatenate((g[..., 1:, 0], g[..., 0, 1:], off[..., None]), -1)
    delta = top - refs
    by_op = delta.mean(1)
    avg = by_op.mean(1)
    worst = delta.mean(2).min(1)
    keep = ((avg[:, None] * 8 - by_op) / 7).min(1) > EPS
    good = (
        passed[:, None] & keep & (avg >= np.array([0.01, 0.01, 0.01, 0.01, 0.03]) - EPS)
    )
    return {
        "average": avg,
        "worst": worst,
        "priority": good[:, :2] & (worst[:, :2] >= -0.01 - EPS),
        "internal": good[:, 2:],
        "versusFull": (top[..., 0] - full).mean((1, 2)),
    }


def evaluate(index, truth, f):
    cond = inclusion(f["include"])
    split = f["split"].astype(int)
    if not np.all(split == [0, 0, 1, 1]):
        raise ValueError("Expected two opposing hypotheses")
    choose = cond[:, split[0]]
    weight = law(ENV)
    group = np.eye(8)[index[:, 0]] / 16

    def integrate(prob, votes):
        return (
            np.einsum(
                "ewhra,mhrtj,wt,tg->megaj",
                prob,
                votes.astype(float),
                truth,
                group,
                optimize=True,
            )
            / 2
        )

    prior = np.broadcast_to(f["before"][:, :, None], f["after"].shape)
    off = np.broadcast_to(f["off"][:, :, None, :, None], prior.shape)
    uncond = weight[..., None]
    g = (
        0.5
        + integrate(uncond, prior)
        + integrate(uncond * choose[:, None, :, None, :], f["after"] - prior)
    )
    full = 0.5 + integrate(uncond, f["after"])[..., 0, 0]
    disabled = 0.5 + integrate(uncond, off)[..., 0, 0]
    return {
        "groups": g,
        "ceiling": bound(cond),
        "full": full,
        "off": disabled,
        **gates(g, full, disabled, f["passed"]),
    }


def inputs():
    if LOCK != PINS[7375]:
        raise ValueError("Changed priority rules")
    d = io.load(src.DEST, PINS[7369])
    return d["index"], d["truth"], io.load(p.DEST, LOCK)


def report():
    return {
        "run": 7376,
        "registration": p.REG,
        "sources": [PINS[7369], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Groups model × environment × operation × priority × predictor. Compare split-first internal with uniform, agreement-first, split-first weighted and probe-only direct controls, and inactive. Ceiling uses known per-environment rates.",
    }, evaluate(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
