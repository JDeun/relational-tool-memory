"""R6173. Lock blind predictions from learned triplets and a direct discrete learner."""

import json
from itertools import combinations, permutations
from time import perf_counter

import numpy as np
import rtm_repair_triplet_counts as counts
import rtm_repair_triplet_data as data

PINS = data.PINS
io = data.io
DEST = data.file(6173, "triplet-policy")
COHORTS = ("two", "three")
MODELS = ("qwen", "gemma")
ARMS = (
    "joint",
    "episode",
    "triplet",
    "off",
    "uniform",
    "rotate",
    "logistic",
    "outside",
    "counts",
)
SEEDS = (617002, 617003)


def fitted(i):
    n = 6171 + i
    path = data.file(n, "triplet-" + MODELS[i])
    z = io.load(path, PINS[n])
    m = json.loads(path.read_text())
    if (
        tuple(m["seeds"]) != SEEDS
        or tuple(m["arms"]) != ARMS[:-1]
        or m["source"] != PINS[6170]
        or m["name"] != MODELS[i]
        or m["registration"] != data.REG
    ):
        raise ValueError("Unexpected fit")
    return z, m


def encode(a, prefix, mode="clean"):
    def get(k):
        return a[prefix + "_" + k]

    s = get("source")
    query = get("query")
    sign = get("report") * np.where(get("receipt") == "", 1, -1)
    if mode == "damage":
        sign[:, 0] *= -1
    if mode == "rotate":
        sign = np.roll(sign, 1, axis=1)
    indices = np.array(list(permutations(range(s.shape[1]), 3)), int).T
    bits = np.zeros((len(s), indices.shape[1]), np.int32)
    for side, ids in enumerate((s, get("context"))):
        row = [query[:, side, None]] + [ids[:, k] for k in indices]
        for j, (left, right) in enumerate(combinations(row, 2)):
            bits += (left == right) * (1 << (side * 6 + j))
    bins = np.zeros_like(bits)
    for j, k in enumerate(indices):
        bins += (sign[:, k] > 0) * (1 << j)
    bins += (get("raw")[:, None] > 0) * 8
    return bits, bins


def report():
    a = io.load(data.DEST, PINS[6170])
    z = [fitted(i)[0] for i in range(2)]
    keys, bins = encode(a, "train")
    start = perf_counter()
    fit = counts.fit(keys, bins, a["train_target"])
    elapsed = perf_counter() - start
    out = dict(fit)
    for prefix in COHORTS:
        keys, bins = encode(a, prefix)
        direct = counts.predict(keys, bins, fit)
        scores = np.stack([v[prefix + "_score"] for v in z], 1)
        prob = np.concatenate(
            (
                1 / (1 + np.exp(-scores)),
                np.broadcast_to(direct, (2, 2, 1, len(direct))),
            ),
            2,
        )
        if prob.shape != (2, 2, 9, len(keys)) or not np.isfinite(prob).all():
            raise ValueError("Unexpected score")
        for k, v in {
            "prob": prob,
            "first": prob >= 0.5,
            "buy": np.maximum(prob, 1 - prob) < 0.86,
        }.items():
            out[prefix + "_" + k] = v
    return {
        "run": 6173,
        "registration": data.REG,
        "sources": [PINS[n] for n in (6170, 6171, 6172)],
        "models": MODELS,
        "seeds": SEEDS,
        "arms": ARMS,
        "seconds": elapsed,
        "layout": "Training signature selection on 6144+2048. Candidate encoding and model scores exclude test targets and path order. Decisions by seed, model, arm, held observation.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
