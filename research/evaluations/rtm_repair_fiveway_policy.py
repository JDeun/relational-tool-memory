"""R7294. One copy per ticket for five panels with identical late writes."""

import numpy as np
import rtm_repair_fitcase_policy as prev
import rtm_repair_reweigh_policy as fourth

io, PINS = prev.io, prev.PINS
prior = prev.prior
base = prior.prev
PANELS = (*prev.PANELS, (7285, prior.src))
REG = "b88c7602e52deee2ea87b79f2ab2c1f7164e84f6"
SOURCES = tuple(
    sorted(set(base.SOURCES) | {7270, 7271, 7272, 7273, 7285, 7286, 7287, 7288})
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-fiveway-{label}.json"


DEST = file(7294, "policy")


def inspections(n):
    if n in base.PANELS:
        stop = {7186: base.dev.first, 7201: base.dev.second}.get(n)
        old = (
            io.load(stop.DEST, PINS[n + 9])
            if stop
            else io.load(base.last.DEST, PINS[n + 6])
        )
        return old["state" if stop else "stopState"][..., 1, :], old["calls"][..., 1, :]
    p = prior if n == 7285 else fourth
    f = io.load(p.DEST, PINS[n + 3])
    return f["state"], f["calls"]


def bank(data, raw, stage):
    if stage not in (1, 24):
        raise ValueError("Unknown late write")
    margin = base.gain.base.margin(raw["logits"])
    d, a = base.dev.signals(data, raw["hidden"])
    e = a * (1 - abs(d))
    scores = np.stack(
        [
            np.broadcast_to(margin[0], d.shape),
            margin[stage : stage + 4],
            margin[stage + 4 : stage + 8],
            d + e,
        ],
        -1,
    )
    return np.concatenate(
        [base.gain.base.vote(scores), base.gain.grid(margin[0], d, e).swapaxes(1, 2)],
        -1,
    ).astype(np.int8)


def load_data():
    return [io.load(src.DEST, PINS[n]) for n, src in PANELS]


def get_raw(n, src, j):
    return io.load(src.file(n + 1 + j, src.MODELS[j]), PINS[n + 1 + j])


def report():
    banks = []
    path = []
    for (n, src), data in zip(PANELS, load_data(), strict=True):
        banks.append(
            [bank(data, get_raw(n, src, j), 24 if n < 7270 else 1) for j in range(2)]
        )
        path.append(inspections(n))
    if base.gain.PAIRS[29] != (2, 1):
        raise ValueError("Unexpected direct grid")
    return {
        "run": 7294,
        "registration": REG,
        "sources": [PINS[i] for i in SOURCES],
        "panels": [n for n, _ in PANELS],
        "pairs": base.gain.PAIRS,
        "layout": "Panel, model, observed orientation, ticket, method. Off, relation, fusion, standalone, grid of 81. Probe decisions use the 0.01 price.",
    }, {
        "raw": np.array(banks),
        "state": np.stack([x[0] for x in path]),
        "calls": np.stack([x[1] for x in path]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
