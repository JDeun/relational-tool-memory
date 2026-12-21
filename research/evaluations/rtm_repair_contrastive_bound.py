"""R6489. Exhaust all strict score cutoffs with and without ordinary controls."""

import numpy as np
import rtm_repair_intent_outcome as prev

p = prev.p
io = prev.io
PINS = prev.PINS
REG = "c9846b5af066b72cba602c79530794e8202e116f"
COLS = (
    "maxAction",
    "maxBoth",
    "maxSafeAction",
    "maxSafeBoth",
    "feasible",
    "pairRank",
    "peakBalanced",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-contrastive-{label}.json"


DEST = file(6489, "bound")


def limits(paired, general):
    a, b = paired
    values = np.r_[a, b, general]
    if not np.isfinite(values).all() or len(a) != 48 or len(b) != 48:
        raise ValueError("Expected 48 finite pairs")
    threshold = np.r_[-np.inf, np.unique(values)]
    up = a[None] > threshold[:, None]
    down = b[None] > threshold[:, None]
    action = up.sum(1)
    both = (up & ~down).sum(1)
    ok = down.sum(1) <= 2
    safe = ok & ~(general[None] > threshold[:, None]).any(1)
    rank = 0.5 + 0.5 * np.sign(a - b).mean()
    top = 0.5 + 0.5 * (up.mean(1) - down.mean(1)).max()
    result = np.array(
        [
            action[ok].max(),
            both[ok].max(),
            action[safe].max(),
            both[safe].max(),
            (safe & (action >= 36) & (both >= 34)).any(),
            rank,
            top,
        ]
    )
    if not len(general):
        result[2:5] = -1
    return result


def report():
    k = io.load(prev.score.DEST, PINS[6484])
    raw = io.load(p.DEST, PINS[6483])

    def group(rows):
        return np.stack(
            [
                limits(s[k["ix"]], s[96:] if name != "contrast" else np.array([]))
                for name, s in zip(p.GATES, rows, strict=True)
            ]
        )

    return {
        "run": 6489,
        "registration": REG,
        "sources": [PINS[n] for n in (6483, 6484)],
        "columns": COLS,
        "gates": p.GATES,
        "layout": "Per model and gate. First two maxima require at most two report false opens. Safe additionally requires no ordinary openings, -1 when unavailable. Feasible requires both action and paired requirements at the same cutoff. Rank counts half for ties. Peak balanced is unconstrained. Retrospective diagnostics only.",
    }, {"limits": np.stack([group(rows) for rows in raw["scores"]])}


if __name__ == "__main__":
    io.save(DEST, *report())
