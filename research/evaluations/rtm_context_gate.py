"""R5848. Tune bounded memory weight and discrepancy-driven checks on prior tools only."""

from itertools import product

import numpy as np
import rtm_context_score as source

io = source.io
ARMS = source.ARMS
BASE = ARMS.index("baseLogits")
REG = "be3a1aaef672e4fdd4cc4ba651876f844481fb7d"
OLD = "c53bd40d4e40851a0829a1645ca1f70eeb567571bc31753c1416b73cb04c6d43"
DEST = source.plan.file(5848, "gate")
GRID = np.array(list(product([0, 0.125, 0.25, 0.5, 1], [0, 0.25, 1])), float)


def decide(prob, w, lam):
    q = np.asarray(prob, dtype=float)
    if q.shape[-2:] != (len(ARMS), 48) or not ((0 <= q) & (q <= 1)).all():
        raise ValueError("Expected probabilities on 48 items per approach")
    p = q[..., BASE : BASE + 1, :]
    w = np.asarray(w)[..., None]
    lam = np.asarray(lam)[..., None]
    if not (((0 <= w) & (w <= 1)).all() and ((0 <= lam) & (lam <= 1)).all()):
        raise ValueError("Invalid coefficients")
    z = p + w * (q - p)
    risk = z * (1 - z) + lam * (p - q) ** 2
    ranks = np.random.default_rng(583801).permutation(48)
    order = np.lexsort((np.broadcast_to(ranks, risk.shape), -risk))
    mask = np.argsort(order, axis=-1) < 12
    return z, mask, order


def choose(q, y):
    if (
        q.shape != (2, 2, len(ARMS), 48)
        or y.shape != (48,)
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Expected clean and swapped plans from both backbones")
    curve = []
    for w, lam in GRID:
        z, mask, _ = decide(q, w, lam)
        curve.append(np.where(mask, 0.04, (z - y) ** 2).mean(-1))
    loss = np.stack(curve, axis=-1)
    objective = 0.75 * loss[0] + 0.25 * loss[1]
    choice = objective.argmin(-1)
    return {
        "grid": GRID,
        "loss": loss,
        "objective": objective,
        "choice": choice,
        "selected": GRID[choice],
    }


def report():
    v = io.load(source.DEST, OLD)
    selected = choose(v["prob"][:2, 0], v["truth"])
    return {
        "registration": REG,
        "run": 5848,
        "source": OLD,
        "arms": ARMS,
        "models": source.plan.MODELS,
        "axes": "loss=[clean,swapped],model,arm,grid. selected ends in [weight,priority]. Fitted on original 12 tools from R5847 only.",
    }, selected


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
