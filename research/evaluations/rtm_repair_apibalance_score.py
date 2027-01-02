"""R7433. Separate language allocation and within-language ranking effects."""

import numpy as np
import rtm_repair_apibalance_policy as p
from rtm_repair_apicheck_score import scoring

io, PINS = p.io, p.PINS
LOCK = "5d80c4335d5c4b149ccf2cfe71628d7e31210c73fe625db114fdef448a7b6847"
COMMIT = "0692c9ea1e1c098e5bdb14cbdac2e9c5804cb1eb"
DEST = p.file(7433, "score")


def inputs():
    if LOCK != PINS[7432]:
        raise ValueError("Changed quota")
    return io.load(p.DEST, LOCK), io.load(p.prior.file(7430, "score"), PINS[7430])


def evaluate(z, r):
    y = r["scores"].copy()
    initial = y[..., 0]
    lang = z["language"]
    y[..., 1] = np.where(z["selected"], 1.0, initial)
    # Hold the high-eight and random comparisons fixed from R7430.
    table = scoring(y, lang, np.array([1.0]))
    delta = table["language"][..., 1] - r["language"][..., 1]
    base = table["language"][..., 3]
    null = []
    for i in range(2):
        subset = initial.reshape(-1, 16, 32)
        x = (subset * (lang == i)).sum(-1).reshape(2, 2, 16) / 16
        corrected = x + (1 - x) * z["counts"][..., i] / 16
        null.append(corrected.mean(-1))
    ref = np.stack(null, -1)
    alloc = ref - base
    rank = r["language"][..., 1] - ref
    passed = (
        (delta[..., 1] >= 0.02 - 1e-12)
        & (table["language"][..., 1] >= base - 1e-12).all(2)
        & (delta.mean(-1) >= -0.01 - 1e-12)
    )
    return {
        "mean": table["mean"][..., 1],
        "language": table["language"][..., 1],
        "difference": delta,
        "allocation": alloc,
        "ranking": rank,
        "matched": ref,
        "repair": passed,
        "useful": table["useful"],
        "internal": table["internal"],
    }


def report():
    return {
        "run": 7433,
        "registration": p.REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [PINS[7430], LOCK],
        "layout": "Models by internal/text. Low four per language. Allocation gain uses uniform selection within each language at the global schedule count. Ranking gain is original global policy minus that reference. High and uniform checks stay fixed.",
    }, evaluate(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
