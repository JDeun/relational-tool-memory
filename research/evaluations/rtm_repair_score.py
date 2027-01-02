"""R6086. Score initial predictions and actual probe-assisted outcomes."""

import numpy as np
import rtm_repair_actions as actions

plan = actions.plan
data = actions.data
PINS = actions.PINS
io = actions.io
DEST = data.file(6086, "score")


def evaluate(v, raw, target, far):
    p, buy, exact = v["prob"], v["buy"], raw["exact"]
    if not np.array_equal(exact, (raw["fix"] == 0) == target):
        raise ValueError("Unexpected intervention outcome")
    scores = (p - target) ** 2
    before = (p >= 0.5) == target
    loss = (~exact).astype(float) + 0.2 * buy

    def split(t):
        return np.stack(
            [
                t[..., mask].reshape(2, 8, 12, -1).mean(-1)
                for mask in (np.ones_like(far), ~far, far)
            ],
            -1,
        )

    brier = split(scores)
    cost = split(loss)
    pre = split(before)
    completed = split(exact)
    delta = brier - brier[:, :1]
    saving = delta.mean(2)
    se = delta.std(2, ddof=1) / np.sqrt(12)
    fees = cost.mean(2)
    safe = (fees[:, :1, :][:, :, [0, 2]] <= fees[:, :, [0, 2]] + 1e-12).all(-1)
    passed = (saving[..., 0] >= 0.01) & (saving[..., 0] > 2 * se[..., 0]) & safe
    return {
        "brier": brier,
        "cost": cost,
        "before": pre,
        "completed": completed,
        "saving": saving,
        "se": se,
        "passed": passed,
        "improved": passed[:, 3],
        "unique": passed[:, 1:].all(-1),
        "corrected": ((~before) & exact).sum((-2, -1)),
        "predictionsChanged": (
            (v["revision"][:, 0] >= 0.5) != (v["revision"][:, 1] >= 0.5)
        ).sum((-2, -1)),
        "farBought": (buy & far).sum((-2, -1)),
    }


def report():
    v = io.load(plan.DEST, PINS[6084])
    raw = io.load(actions.DEST, PINS[6085])
    order = data.schedule()[12:]
    target = order < 2
    far = order % 2 == 1
    values = evaluate(v, raw, target, far)
    return {
        "run": 6086,
        "registration": data.REG,
        "sources": [PINS[n] for n in (6084, 6085)],
        "arms": plan.ARMS,
        "layout": "Brier and cost per model, method and tool pair. Last axis is all, near, far. Positive saving favors joint. Before and completed are fractions correct.",
        "improved": bool(values["improved"].all()),
        "unique": bool(values["unique"].all()),
    }, {"target": target, "far": far, **values}


if __name__ == "__main__":
    io.save(DEST, *report())
