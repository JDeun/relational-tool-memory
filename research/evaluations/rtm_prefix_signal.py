"""R5875. Separate directional retrieval, transfer through later blocks and changed decisions."""

import numpy as np
import rtm_prefix_blend as blend
import rtm_prefix_locks as locks
import rtm_prefix_score as score

REG = "0bf422cb60abe3fd16c502ba3f2493e89df525ca"
LOCK = locks.PINS.get(5874)
io = score.io
DEST = score.plan.data.file(5875, "signal")
COLUMNS = (
    "retrieval",
    "active",
    "direct",
    "swapped",
    "transmission",
    "alignedShift",
    "corrected",
    "damaged",
    "absChange",
    "absOdd",
    "absAttention",
)


def align(x, y):
    return 0.5 + 0.5 * np.sign(x) * np.sign(y)


def measure(scores, margin, y):
    if (
        scores.shape != (3, 48)
        or margin.shape != (48,)
        or y.shape != (48,)
        or not np.isin(y, [0, 1]).all()
        or not np.isfinite(scores).all()
        or not np.isfinite(margin).all()
    ):
        raise ValueError("Expected paired scores and binary labels")
    on, base, swapped = scores
    sign = 2 * y.astype(float) - 1
    odd = (on - swapped) / 2
    correct = (sign * on > 0) & (sign * base < 0)
    damage = (sign * on < 0) & (sign * base > 0)
    items = np.stack(
        [align(x, sign) for x in (margin, on, base, swapped)]
        + [
            align(odd, margin),
            align(odd, sign),
            correct,
            damage,
            np.abs(on - base),
            np.abs(odd),
            np.abs(margin),
        ]
    )
    tool = items.reshape(len(COLUMNS), 12, 4).mean(-1)
    return {
        "items": items,
        "tool": tool,
        "mean": tool.mean(-1),
        "se": tool.std(axis=-1, ddof=1) / np.sqrt(12),
        "odd": odd,
        "margin": margin,
        "counts": np.array([correct.sum(), damage.sum()]),
        "ties": np.count_nonzero(
            np.stack([margin, on, base, swapped, odd]) == 0, axis=1
        ),
    }


def report():
    v = io.load(score.plan.DEST, score.LOCK)
    results = io.load(score.DEST, LOCK)
    y = results["truth"][0, 0]
    rows = []
    for i in range(2):
        _, a = score.plan.load(i)
        margin = blend.read_margin(a)
        rows.append(measure(v["score"][i, :3, 64:], margin[64:], y))
    return {
        "run": 5875,
        "registration": REG,
        "sources": [score.LOCK, LOCK],
        "models": score.plan.MODELS,
        "columns": COLUMNS,
        "axes": "mean, se by model and column. tied signs score 0.5. counts = strict corrections, damage. ties = retrieval, active, direct, swapped, odd.",
    }, {k: np.stack([v[k] for v in rows]) for k in rows[0]}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
