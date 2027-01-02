"""R7213. Frozen external controls with independently varied relation and case gains."""

import numpy as np
import rtm_repair_repeatlate_policy as panel
from rtm_repair_latepair_policy import base, old, wide

src, io, PINS = panel.src, panel.io, panel.PINS
REG = "fae1cca80363c458cfb95ed23232748bf6f83769"
GAINS = (0, 0.5, 1, 2, 4, 8, 16, 32, 64)
PAIRS = tuple((g, h) for g in GAINS for h in GAINS)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-gainpair-{label}.json"


DEST = file(7213, "policy")


def grid(off, d, ed):
    if (
        off.shape != (128,)
        or d.shape != (4, 128)
        or ed.shape != d.shape
        or not np.isfinite(off).all()
        or not (abs(d) + abs(ed) <= 1 + 1e-12).all()
    ):
        raise ValueError("Expected a neutral margin and bounded late signals")
    g, h = np.asarray(PAIRS).T[:, :, None]
    return base.vote(off + g * d[:, None] + h * ed[:, None]).astype(np.int8)


def relation(data):
    route = data["index"][:, :2].copy()
    labels, _, rows = base.readers(
        data["historyExample"],
        data["example"],
        route,
        data["receipt"],
        data["historyIndex"],
    )
    beta = data["beta"].copy()
    beta[-4:] = 0
    d = old.previous.strength(data["gram"], route, rows, beta)[:4]
    return labels[:4], d


def observe(hidden, neutral, order, variant, labels, d):
    ed = wide.retrieve(hidden, order, variant, labels, d)
    return grid(base.margin(neutral), d, ed)


def report():
    data = io.load(src.DEST, PINS[7201])
    labels, d = relation(data)
    votes = []
    for j, name in enumerate(src.MODELS):
        raw = io.load(src.file(7202 + j, name), PINS[7202 + j])
        votes.append(
            observe(
                raw["hidden"],
                raw["logits"][0],
                data["order"],
                data["historyIndex"][:, 3],
                labels,
                d,
            )
        )
    return {
        "run": 7213,
        "registration": REG,
        "sources": [PINS[n] for n in range(7201, 7204)],
        "pairs": PAIRS,
        "layout": "External choices for both models and four label states. Add g times d and h times ed to the neutral margin. Only pre-write markers and the neutral output are read.",
    }, {"grid": np.stack(votes)}


if __name__ == "__main__":
    io.save(DEST, *report())
