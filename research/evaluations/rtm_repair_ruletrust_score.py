"""R7349. Exact mixtures over independent slots; no environment input to the policy."""

import numpy as np
import rtm_repair_ruleprobe_policy as prior
import rtm_repair_ruleprobe_score as base
import rtm_repair_ruletrust_policy as p

io, PINS = p.io, p.PINS
LOCK = "4aa32a13ea5bf3ea9e82f2cb3b564e7ca2fbe4c125fe04414275aafdf7c569bc"
COMMIT = "9ae7502243413fdb3086de85ddc10122ff43b024"
DEST = p.file(7349, "score")
EPS = 1e-12


def world():
    good, e = p.ENV.T
    past = np.repeat(((1 - good) / 3)[:, None], 4, 1)
    past[:, 0] = good
    return past[:, :, None] * np.stack([1 - e, e], 1)[:, None, :]


def peers(f):
    # Generating function over (double disagreement, single disagreement).
    # Slots without a direction add no count to either category.
    bins = f["bins"]
    c = f["category"]
    prob = np.einsum("ehb,shbk->esk", world(), c[..., None] == np.arange(4))
    mass = np.zeros((12, 16, len(bins)))
    mass[:, :, 0] = 1
    for s in range(16):
        q = prob[:, s]
        keep = mass[:, s].copy()
        updated = mass * (q[:, 0] + q[:, 3])[:, None, None]
        for k, axis in [(1, 0), (2, 1)]:
            source = bins.sum(1) < 15
            dest = bins[:, axis] > 0
            updated[:, :, dest] += mass[:, :, source] * q[:, k, None, None]
        updated[:, s] = keep
        mass = updated
    if not np.allclose(mass.sum(-1), 1, rtol=0, atol=EPS):
        raise ValueError("Mass lost")
    return mass


def integrate(f):
    law = peers(f)
    chosen = np.eye(4)[f["state"]]
    weights = world()
    mix = np.einsum("esk,ehb,shbkar->esbra", law, weights, chosen, optimize=True)
    edits = np.einsum(
        "esk,ehb,shbka->esa",
        law,
        weights,
        f["state"] != np.arange(4)[None, :, None, None, None],
        optimize=True,
    )
    return {"law": law, "mix": mix, "edit": edits}


def gates(g, passed):
    diff = g[..., 0, 5, None] - g[..., [1, 3], 5]
    mean = diff.mean(1)
    trust = (
        (mean.mean(1) >= 0.01 - EPS)
        & (((mean.sum(1, keepdims=True) - mean) / 7).min(1) > EPS)
        & (diff.mean(2).min(1) >= -0.01 - EPS)
        & passed[:, None]
    )
    refs = base.summarize(g[..., 0, :], passed)
    return {"trust": trust, "internal": refs["internal"], "gaps": refs["gaps"]}


def grade(idx, v, x):
    mix = x["mix"][:, idx[:, :2] @ np.array([2, 1])]
    workers = []
    for raw in v["raw"]:
        ticket = 0.5 + np.einsum(
            "etbra,rbtj,t->etaj", mix, raw, 0.5 - idx[:, 2], optimize=True
        )
        workers.append(
            np.stack([ticket[:, idx[:, 0] == g].mean(1) for g in range(8)], 1)
        )
    groups = np.stack(workers)
    return {"groups": groups, **gates(groups, v["passed"])}


def inputs():
    if LOCK != PINS[7348]:
        raise ValueError("Changed choices")
    return p.inputs()["index"], io.load(prior.DEST, PINS[7342]), io.load(p.DEST, LOCK)


def report():
    idx, v, f = inputs()
    x = integrate(f)
    return {
        "run": 7349,
        "registration": p.REG,
        "sources": [PINS[7339], PINS[7342], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Law by environment, target slot, other counts. Mix by environment, slot, observed probe reversal, final signs, policy. Groups by model, environment, operation, policy, method. Trust vs fixed and no change.",
    }, {**x, **grade(idx, v, x)}


if __name__ == "__main__":
    io.save(DEST, *report())
