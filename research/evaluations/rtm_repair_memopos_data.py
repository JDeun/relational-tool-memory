"""R7488. New position and control tasks under a fixed, previously measured gate."""

import numpy as np
import rtm_repair_memobind_data as prior
from rtm_repair_memopos_feature import encode

io, PINS, MODELS, ROWS = prior.io, prior.PINS, prior.MODELS, prior.ROWS
REG = "3d1454889ea938ac11d3dd98a1a299dde30f658b"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memopos-{label}.json"


DEST = file(7488, "data")


def unique(d, old):
    names = set(d["operators"].flat)
    args = set(d["runs"][:, :, 0].flat)
    if len(names) != 64 or len(args) != 96:
        raise ValueError("Nonunique tasks")
    for before in old:
        if names.intersection(before["operators"].flat) or args.intersection(
            before["runs"][:, :, 0].flat
        ):
            raise ValueError("Repeated operation or argument")


def report():
    from rtm_repair_memopos_control import entries as ctrl
    from rtm_repair_memopos_sequence import entries as seq

    api = prior.prior.prior.prior
    history = [
        io.load(m.DEST, PINS[n])
        for n, m in [(7435, api), (7447, prior.prior.prior), (7475, prior)]
    ]
    locked = io.load(prior.file(7478, "policy"), PINS[7478])
    d = api.panel(seq() + ctrl(), history[0]["general"])
    unique(d, history)
    del d["general"]
    assignment = history[2]
    for k in ("display", "instructions", "aliases", "styles", "headers", "train"):
        d[k] = assignment[k]
    d["gate"] = locked["gates"][..., 0]
    d["oldPhi"], d["testPhi"] = encode(d["runs"])
    d["trainOld"], d["trainPhi"] = encode(d["train"])
    d["known"] = assignment["runs"][[16, 23]]
    d["knownOld"], d["knownNew"] = encode(d["known"])
    if not np.array_equal(d["trainOld"], assignment["trainPhi"]):
        raise ValueError("Changed base encoder")
    for j, m in enumerate(MODELS):
        r = io.load(prior.file(7476 + j, m), PINS[7476 + j])
        ix = slice(1408, 1920)
        d[m + "_auxIds"] = r["neutral"][ix]
        d[m + "_auxLen"] = r["tokens"][ix]
    return {
        "run": 7488,
        "registration": REG,
        "sources": [PINS[n] for n in (7435, 7447, 7475, 7476, 7477, 7478)],
        "layout": "R7435 train, R7475 names and R7478 gate. Fresh tasks 0..7 location, 8..15 order, 16..31 other. Exact collision cases kept separate for diagnosis.",
    }, d


if __name__ == "__main__":
    io.save(DEST, *report())
