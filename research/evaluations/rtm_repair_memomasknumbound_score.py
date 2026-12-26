"""R7916. Bound common decision selection by allowing a truth-aware oracle."""

import numpy as np
import rtm_repair_memomasknumbound_policy as p

io, PINS = p.io, p.PINS
LOCK = "eab25712bbaeac12d68142de3e17d6e80438e483212b1ff5b71692689b83e26a"
COMMIT = "dac7366f5ab2b4b1733c6c55a5c9a3827a6aff99"
DEST = p.file(7916, "score")


def evaluate(x):
    gap = x["gap"]
    if gap.shape != (2, 64, 2, 2, 2, 2, 2) or not np.isin(gap, range(-2, 3)).all():
        raise ValueError("Unexpected gap")
    # Optimistic relaxation: a free tie is available at every (tool, truth).
    choices = gap.reshape(2, 64, 8, 2, 2).astype(np.int16)
    best = np.stack([choices.max(2), -choices.min(2)], 2).clip(min=0)
    best = np.concatenate([best, best.max(3, keepdims=True)], 3)
    ceiling = best.mean((1, 2)) / 2
    active = best.reshape(2, 16, 4, 2, 3, 2).any((2, 3))
    families = active.sum(1)
    floor = np.minimum(1.0, np.exp2(1 - families))
    excluded = (ceiling < 0.02) | (floor > 0.05)
    return {
        "best": best,
        "ceiling": ceiling,
        "families": families,
        "floor": floor,
        "excluded": excluded,
    }


def report():
    if LOCK != PINS[7915]:
        raise ValueError("Changed predictions")
    return {
        "run": 7916,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Half-point best by backbone, tool, truth, masked/full/either, external/constant. Upper bound on credit difference and lower bound on raw two-sided sign-flip p with uniform tool and truth weights.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
