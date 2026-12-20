"""R6159. Freeze all matched purchase decisions before the shifted reliability audit."""

import json

import numpy as np
import rtm_repair_balance_data as data
import rtm_repair_bridge_policy as base

N = data.N
PINS = data.PINS
io = data.io
DEST = data.file(6159, "balance-policy")
VARIANTS = ("original", "paired")
ARMS = base.ARMS


def fitted(i):
    n = 6157 + i
    path = data.file(n, "balance-" + base.MODELS[i])
    z = io.load(path, PINS[n])
    m = json.loads(path.read_text())
    if (
        m["registration"] != data.REG
        or m["source"] != PINS[6156]
        or tuple(m["variants"]) != VARIANTS
        or tuple(m["arms"]) != ARMS[:6]
        or m["name"] != base.MODELS[i]
    ):
        raise ValueError("Unexpected cohort")
    return z, m


def cohort(a, j):
    if not j:
        return {k: v for k, v in a.items() if not k.startswith("paired_")}
    return {k[7:]: v for k, v in a.items() if k.startswith("paired_")}


def report():
    a = io.load(data.DEST, PINS[6156])
    scores = np.stack([fitted(i)[0]["score"] for i in range(2)], axis=1)
    prob = []
    counts = []
    paths = []
    for j in range(2):
        x = cohort(a, j)
        path = base.paths(x)
        estimate, table = base.counts(x, path)
        raw = (x["raw"][N:] == 1).astype(float)
        direct = np.stack((estimate, raw, np.full_like(raw, 0.5)))
        prob.append(
            np.concatenate(
                [1 / (1 + np.exp(-scores[j])), np.stack([direct, direct])], 1
            )
        )
        paths.append(path)
        counts.append(table)
    p = np.stack(prob)
    np.testing.assert_array_equal(paths[0][N:], paths[1][N:])
    if p.shape != (2, 2, 9, 384) or not np.isfinite(p).all():
        raise ValueError("Bad margins")
    return {
        "run": 6159,
        "source": [PINS[n] for n in (6156, 6157, 6158)],
        "registration": data.REG,
        "models": base.MODELS,
        "variants": VARIANTS,
        "arms": ARMS,
        "layout": "Original and paired then model, arm, held observation. Same purchase decisions for all reliability distributions.",
    }, {
        "prob": p,
        "first": p >= 0.5,
        "buy": np.maximum(p, 1 - p) < 0.86,
        "paths": np.stack(paths),
        "counts": np.stack(counts),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
