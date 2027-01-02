"""R8140. Freeze paired actions indexed by estimated states at both budgets."""

import numpy as np
import rtm_repair_memopairwrite_data as p
from rtm_repair_memoorigin_policy import POLICIES
from rtm_repair_memooriginuse_data import sample

io, PINS = p.io, p.PINS
REG = "47ed62bc64921dda3fd9517a5f78b9532035e965"
SEED = 814001


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memooriginuse-{label}.json"


DEST = file(8140, "policy")


def states(h):
    if (
        h["pre"].shape != (2, 1024, 8, 6)
        or h["paths"].shape != h["pre"].shape
        or not np.isin(h["obs"], (0, 1)).all()
    ):
        raise ValueError("Bad decision grid")
    raw = h["obs"] @ np.array([2, 1])
    return np.concatenate(
        [h["pre"][0], h["paths"][0], h["pre"][1], h["paths"][1], raw[..., None]], -1
    )


def report():
    keys = io.load(p.DEST, PINS[8122])["keys"]
    amount = io.load(p.file(8125, "policy"), PINS[8125])["amount"]
    h = sample(keys, SEED)
    return {
        "run": 8140,
        "registration": REG,
        "seed": SEED,
        "sources": [PINS[8122], PINS[8125]],
        "policies": POLICIES,
        "layout": "North-fitted R8125 action table on each visible state. State choices in blocks of six methods (four before review, four after, eight before, eight after), then both noisy reports unchanged. Each budget sees the same two current reports.",
    }, dict(**h, amount=amount, states=states(h))


if __name__ == "__main__":
    io.save(DEST, *report())
