"""R7231. Freeze inspection corrections, stopping decisions and direct gain pairs."""

import numpy as np
import rtm_repair_valuelate_policy as panel
from rtm_repair_gainpair_policy import PAIRS, observe, relation
from rtm_repair_latetrust_policy import POLICIES, old, transfer
from rtm_repair_stopaudit_policy import PRICE, choose
from rtm_repair_valuelate_tools import execute

REG, io, PINS, src, READERS = panel.REG, panel.io, panel.PINS, panel.src, panel.READERS


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-valuegrid-{label}.json"


DEST = file(7231, "policy")


def decide(data, fixed, raws, alpha, estimate):
    full = transfer(data, fixed, alpha, estimate, execute)
    stop = choose(full["q"], estimate[1], full["matches"], full["state"])
    labels, d = relation(data)
    votes = [
        observe(
            raw["hidden"],
            raw["logits"][0],
            data["order"],
            data["historyIndex"][:, 3],
            labels,
            d,
        )
        for raw in raws
    ]
    if len(votes) != 2:
        raise ValueError("Expected two neutral model captures")
    return {
        **full,
        "stopState": stop["state"],
        "calls": stop["calls"],
        "grid": np.stack(votes),
    }


def report():
    alpha = io.load(old.orientation.fit.DEST, PINS[7126])["alpha"]
    estimate = io.load(old.cal.DEST, PINS[7159])["estimate"]
    data = io.load(src.DEST, PINS[7225])
    fixed = io.load(panel.DEST, PINS[7228])
    raws = (
        io.load(src.file(n, name), PINS[n]) for n, name in enumerate(src.MODELS, 7226)
    )
    return {
        "run": 7231,
        "registration": REG,
        "sources": [PINS[n] for n in (7126, 7159, 7225, 7226, 7227, 7228)],
        "policies": POLICIES,
        "readers": READERS,
        "prices": PRICE.tolist(),
        "pairs": PAIRS,
        "layout": "Archive responses and matches, seven correction states, three stopping prices and target call counts. Direct choices use only the neutral output and pre-write evidence for all four label states.",
    }, decide(data, fixed, raws, alpha, estimate)


if __name__ == "__main__":
    io.save(DEST, *report())
