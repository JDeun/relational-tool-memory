"""R8326. Ask once to distinguish a pair under competing history assumptions."""

import numpy as np
import rtm_repair_memopair_data as p
from rtm_repair_memobindroles_policy import stack
from rtm_repair_memopair_support import infer, table

io, PINS = p.io, p.PINS
REG = "df5b63a5c9a1de49215a75411e24b86127cb125e"
PAIRS = np.array(np.triu_indices(8, 1)).T


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memotimehedge-{label}.json"


DEST = file(8326, "policy")


def schedule(ids):
    rules = table()
    pairs = PAIRS[ids]
    left, right = np.moveaxis(pairs, -1, 0)
    state = (rules[left] != rules[right]).argmax(-1)
    return state, np.where(rules[left, state][..., None] == 0, pairs, pairs[..., ::-1])


def reward(sim, observed):
    peaks = infer(sim, observed)["peaks"][:, [0, 2]]
    prob = np.exp(16 * peaks)
    prob /= prob.sum(axis=-1, keepdims=True)
    return prob[:, :, PAIRS].sum(-1)


def decide(r):
    low = r.min(1)
    scores = np.stack([low, r[:, 0], r[:, 1], r.mean(1)], axis=1)
    opt = scores.max(-1)
    ids = (scores >= opt[..., None] - 1e-12).argmax(-1)
    choice, pick = schedule(ids)
    return {
        "choice": choice,
        "pick": pick,
        "opt": opt,
        "guarantee": np.take_along_axis(low, ids, axis=1),
        "reward": r,
    }


def source(x, d):
    sim = x["sim"]
    top = sim.argmax(1)
    for mask in range(256):
        history = np.broadcast_to(d["archiveTruth"], (len(sim), 80, 8)).astype(int)
        history[np.arange(len(sim)), top] ^= (mask >> np.arange(8)) & 1
        yield sim, history


def report():
    d = io.load(p.DEST, PINS[8272])
    rows = []
    for j, name in enumerate(p.MODELS):
        raw = io.load(p.file(8273 + j, name), PINS[8273 + j])
        rows.append(stack([decide(reward(s, h)) for s, h in source(raw, d)]))
    return {
        "run": 8326,
        "registration": REG,
        "sources": [PINS[n] for n in (8272, 8273, 8274)],
        "arms": ["worst", "keep", "drop", "average"],
        "layout": "28 pair utilities for both worlds, plus a fixed question and response-contingent rule for each objective.",
    }, stack(rows)


if __name__ == "__main__":
    io.save(DEST, *report())
