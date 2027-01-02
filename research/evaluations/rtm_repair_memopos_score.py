"""R7492. Separate positional transfer from any benefit of the internal intervention."""

import numpy as np
import rtm_repair_memopos_policy as p
from rtm_repair_memobind_score import exact, holm

io, PINS, src = p.io, p.PINS, p.src
DEST = src.file(7492, "score")
LOCK = "9b557152382932e3b2f1d0e68e465c180bb9cbbf578e11fa7fe40427c1ff7542"
COMMIT = "a8fd84fce0e964ef8aa2e9d200cd61b890f6b1aa"


def evaluate(z):
    x, v = z["paths"], z["votes"]
    if not np.array_equal(z["methods"], p.METHODS) or any(
        t.shape != (2, 32, 2, 2, 2, 2, 2, 16)
        or t.dtype.kind != "i"
        or not np.isin(t, (-1, 0, 1)).all()
        for t in (x, v)
    ):
        raise ValueError("Changed paths")
    source = np.eye(2, dtype=bool)
    key = np.where(
        source[:, :, None, None], np.array([1, -1]), np.array([1, -1])[:, None]
    )
    credit = 1 + v * key[..., None]
    cond = credit.sum((2, 3, 4, 5, 6))
    accuracy = cond.sum(1) / 2048
    language = credit.mean((1, 3, 4, 5, 6)) / 2
    per_style = cond.reshape(2, 2, 16, 16).sum(1)
    diff = per_style[..., :1] - per_style[..., 1:7]
    adjusted = holm(np.apply_along_axis(exact, 1, diff) / 65536.0)
    passed = (
        (diff.sum(1) / 2048 >= 0.02)
        & (adjusted <= 0.05)
        & (language[..., :1] > language[..., 1:7]).all(1)
    )
    # Each operator pair contributes 16 true-function judgments.
    f = (1 + x * np.array([1, -1])[:, None]).reshape(2, 32, 2, 4, 2, 2, 16)[
        :, :, :, [0, 3]
    ]
    score = f.sum((2, 3, 4, 5))
    groups = score.reshape(2, 2, 16, 16)
    domain = groups.mean(2) / 32
    delta = np.concatenate(
        [(groups[:1, ..., 4] - groups[:1, ..., 3]), groups[..., 0] - groups[..., 2]]
    )
    ph = holm(np.apply_along_axis(exact, 1, delta[:, 0]) / 65536.0)
    changes = delta.mean(2) / 32
    success = (changes[:, 0] >= 0.05) & (changes[:, 1] >= -0.02) & (ph <= 0.05)
    scaled = (1 + z["scaled"] * np.array([1, -1])).reshape(2, 32, 2, 4, 2, 2)[
        :, :, :, [0, 3]
    ]
    return {
        "scaled": scaled.reshape(2, 2, 16, -1).mean((2, 3)) / 2,
        "accuracy": accuracy,
        "byDomain": domain,
        "language": language,
        "adjusted": adjusted,
        "byTask": score,
        "paired": diff,
        "good": passed,
        "unique": passed.all(1),
        "positionHolm": ph,
        "positionChange": changes,
        "positionValid": success,
        "subgroups": score.reshape(2, 4, 8, 16).mean(2) / 32,
        "known": p.choose(z["knownGap"]) * np.array([1, -1]),
        "knownDistance": z["knownDistance"],
        "collisions": z["collisions"],
    }


def report():
    if LOCK != PINS[7491]:
        raise ValueError("Not the frozen policy")
    return {
        "run": 7492,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Function-only byDomain split: position then control. Positional family order cosine, Qwen, Gemma. Overall conditional decisions use a separate family of twelve comparisons over sixteen paired styles.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
