"""R6151. Lock first decisions and purchases without enumerating the hidden distribution."""

import json

import numpy as np
import rtm_repair_bridge_data as data

PINS = data.PINS
io = data.io
N = data.N
DEST = data.file(6151, "bridge-policy")
MODELS = ("qwen", "gemma")
ARMS = (
    "joint",
    "episode",
    "adjusted",
    "off",
    "logistic",
    "outside",
    "counts",
    "raw",
    "always",
)


def fitted(i):
    n = 6149 + i
    path = data.file(n, "bridge-" + MODELS[i])
    z = io.load(path, PINS[n])
    m = json.loads(path.read_text())
    if (
        m["source"] != PINS[6148]
        or m["registration"] != data.REG
        or tuple(m["arms"]) != ARMS[:6]
        or m["name"] != MODELS[i]
    ):
        raise ValueError("Foreign predictions")
    return z, m


def paths(a, damaged=False):
    # Independent fixed-sign baseline follows shared endpoint IDs without order.
    signs = a["report"] * np.where(a["receipt"] == "", 1, -1)
    if damaged:
        signs[:, 0] *= -1
    rows = []
    for s, c, v, (i, j) in zip(
        a["source"], a["context"], signs, a["query"], strict=True
    ):
        edge = dict(zip(zip(s, c, strict=True), v, strict=True))
        row = [
            edge[i, y] * edge[x, y] * edge[x, j] for x, y in edge if i != x and j != y
        ]
        if len(row) != 2:
            raise ValueError("Missing relay")
        rows.append(row)
    return np.array(rows)


def counts(a, path):
    bins = path.sum(1) // 2 + 1
    total = np.bincount(bins[:N], minlength=3)
    good = np.bincount(bins[:N][a["raw"][:N] == a["train"]], minlength=3)
    trust = (1 + good) / (2 + total)
    p = trust[bins[N:]]
    return np.where(a["raw"][N:] == 1, p, 1 - p), np.stack([good, total])


def report():
    a = io.load(data.DEST, PINS[6148])
    path = paths(a)
    empirical, table = counts(a, path)
    hard = (a["raw"][N:] == 1).astype(float)
    prob = []
    for i in range(2):
        z, _ = fitted(i)
        pred = 1 / (1 + np.exp(-z["score"]))
        prob.append(np.vstack((pred, empirical, hard, np.full_like(hard, 0.5))))
    p = np.stack(prob)
    if p.shape != (2, 9, 384) or not np.isfinite(p).all():
        raise ValueError("Invalid forecast")
    return {
        "run": 6151,
        "registration": data.REG,
        "sources": [PINS[n] for n in (6148, 6149, 6150)],
        "models": MODELS,
        "arms": ARMS,
        "layout": "P(first field) and whether to buy by model, arm and visible test case. Always-inspect uses neutral pre-check probability. Counts rows correct and total, bins negative, disagreement, positive.",
    }, {
        "prob": p,
        "first": p >= 0.5,
        "buy": np.maximum(p, 1 - p) < 0.86,
        "paths": path,
        "counts": table,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
