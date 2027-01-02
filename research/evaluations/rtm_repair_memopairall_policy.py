"""R8281. Repeat the one-bit decision on every pair of erroneous cells, in isolation."""

from itertools import combinations

import numpy as np
import rtm_repair_memopair_data as p
from rtm_repair_memopair_direct import NAMES, direct
from rtm_repair_memopair_policy import priority
from rtm_repair_memopair_support import infer
from rtm_repair_memopairall_value import value

io, PINS = p.io, p.PINS
REG = "bf22711efa12b524ebefcd87520d86b00f2eae0c"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memopairall-{label}.json"


DEST = file(8281, "policy")


def decide(sim, obs, states):
    h = infer(sim, obs)
    args = sim, obs, h["choice"], h["pastChoice"]
    v = value(*args)
    return {
        "choice": h["choice"],
        "pastChoice": h["pastChoice"],
        "audit": priority(sim, h["mask"]),
        "value": v,
        "pastBetter": v[:, 1] > v[:, 0] + 1e-12,
        "actions": direct(*args, states),
    }


def stack(items):
    return {k: np.stack([s[k] for s in items]) for k in items[0]}


def collect(x, d):
    sim = x["sim"]
    ix = sim.argmax(1)
    rows = []
    for pair in combinations(range(8), 2):
        obs = np.broadcast_to(d["archiveTruth"], (128, 80, 8)).astype(int)
        obs[np.arange(128)[:, None], ix[:, None], list(pair)] ^= 1
        rows.append(decide(sim, obs, x["states"]))
    return stack(rows)


def report():
    d = io.load(p.DEST, PINS[8272])
    rows = [
        collect(io.load(p.file(n, name), PINS[n]), d)
        for n, name in enumerate(p.MODELS, 8273)
    ]
    return {
        "run": 8281,
        "registration": REG,
        "sources": [PINS[n] for n in (8272, 8273, 8274)],
        "readers": NAMES,
        "layout": "Backbone, 28 pairs in lexical order, wording. Actions then index response, row, current or historical, reader. No observed response.",
    }, stack(rows)


if __name__ == "__main__":
    io.save(DEST, *report())
