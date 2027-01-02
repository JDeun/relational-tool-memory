"""R8374. Allocate by token uncertainty on the first discriminating situation."""

import numpy as np
import rtm_repair_memostill_policy as h
import rtm_repair_memostillbudget_policy as b
from rtm_repair_memopair_support import table

io, PINS = h.io, h.PINS
REG = "0a6d8b772015ba91d0495bf8c9066e244ba4ef5e"
NAMES = (
    "soft",
    "uniform",
    "off",
    "hard",
    "hybrid",
    "hidden",
    "char",
    "directHybrid",
    "directHidden",
    "directChar",
    "directWithSoft",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memostillhint-{label}.json"


DEST = file(8374, "policy")


def freeze(gate, prior, x, j):
    votes = gate["one"].astype(int) @ table()
    differs = np.take_along_axis(votes, gate["states"][:, None, :], axis=-1) == 1
    if not differs.any(-1).all():
        raise ValueError("Indistinguishable first-reply candidates")
    row = differs.argmax(-1)
    i = np.arange(len(row))[:, None]
    if (gate["states"][i, row] == gate["choice"][:, None]).any():
        raise ValueError("Inspecting an answered state")

    def gap(name):
        logits = np.stack([x[name + "0"], x[name + "1"]], 1)[i, np.arange(2), row]
        return abs(logits[..., 0].astype(float) - logits[..., 1])

    off = x["testBase"][i, row]
    baseline = abs(off[..., 0].astype(float) - off[..., 1])
    measured = np.stack((gap("soft"), baseline, gap("best")), axis=-1)
    return {"row": row, "gap": np.concatenate((measured, prior["gap"][j]), axis=-1)}


def report():
    gate = io.load(h.DEST, PINS[8353])
    prior = io.load(b.DEST, PINS[8359])
    return {
        "run": 8374,
        "registration": REG,
        "sources": [PINS[n] for n in (8240, 8241, 8351, 8352, 8353, 8359)],
        "arms": NAMES,
        "layout": "First displayed state separating the surviving rules. Gap columns are soft, off, hard, then three reader margins. Quantities do not depend on the second response.",
    }, h.stack([freeze(gate, prior, h.raw(j)[0], j) for j in range(2)])


if __name__ == "__main__":
    io.save(DEST, *report())
