"""R7507. Score both source assignments and all eight preregistered controls."""

import numpy as np
import rtm_repair_memobranch_policy as p
from rtm_repair_memobind_score import exact, holm

io, PINS, src = p.io, p.PINS, p.src
DEST = src.file(7507, "score")
LOCK = "6208c6c5028640ae95e88541c0c31c9a2b4d62161ad111cd22d0feb0a26ee52c"
COMMIT = "c5cee4944bae0f9e420186b8e5e657cabcb200bd"


def evaluate(z):
    v, x, g = z["votes"], z["paths"], z["gates"]
    if (
        any(
            t.shape != (2, 32, 2, 2, 2, 2, 2, 16)
            or t.dtype.kind != "i"
            or not np.isin(t, (-1, 0, 1)).all()
            for t in (v, x)
        )
        or not np.array_equal(z["methods"], p.METHODS)
        or g.shape != (2, 32, 2, 2, 2, 4)
        or g.dtype.kind != "b"
    ):
        raise ValueError("Unexpected methods or panel")
    same = np.eye(2, dtype=bool)
    correct = g == same[..., None]
    simultaneous = correct.all(axis=3)
    both = simultaneous.mean((1, 2, 3))
    both_lang = simultaneous.mean((1, 3))
    source = (
        (both[:, 0] >= 0.65)
        & (both[:, 0] - both[:, 1] >= 0.05)
        & (both_lang[..., 0] >= 0.60).all(1)
    )
    key = np.where(
        same[:, :, None, None], np.array([1, -1]), np.array([1, -1])[:, None]
    )
    points = 1 + v * key[..., None]
    lang = points.mean((1, 3, 4, 5, 6)) / 2
    per = points.sum((2, 3, 4, 5, 6))
    acc = per.sum(1) / 2048
    pairs = per.reshape(2, 2, 16, 16).sum(1)
    diff = pairs[..., :1] - pairs[..., 1:9]
    adj = holm(np.apply_along_axis(exact, 1, diff) / 65536.0)
    passed = (
        (adj <= 0.05)
        & (diff.sum(1) / 2048 >= 0.02)
        & (lang[..., :1] > lang[..., 1:9]).all(1)
    )
    fn = x.reshape(2, 32, 2, 4, 2, 2, 16)[:, :, :, [0, 3]]
    earned = (1 + fn * np.array([1, -1])[:, None]) / 2
    by = earned.mean((2, 3, 4, 5))
    disagreement = (fn[..., 0] != fn[..., 2]).sum((1, 2, 3, 4, 5))
    split = points.reshape(2, 32, 2, 4, 2, 2, 16).sum((1, 2, 4, 5))
    totals = np.stack([split[:, j].sum(1) for j in ([0, 3], [1, 2])], 1) / 2
    channels = z["channels"].reshape(2, 32, 2, 4, 2, 2, 2)[:, :, :, [0, 3]]
    return {
        "accuracy": acc,
        "language": lang,
        "function": by.mean(1),
        "different": disagreement,
        "adjusted": adj,
        "unique": passed.all(1),
        "both": both,
        "bothLanguage": both_lang,
        "sourceValid": source,
        "correctGate": correct.mean((1, 2, 3, 4)),
        "paired": diff,
        "byItem": by,
        "totals": totals,
        "channelOnly": (1 + channels * np.array([1, -1])[:, None]).mean((1, 2, 3, 4, 5))
        / 2,
    }


def report():
    if LOCK != PINS[7506]:
        raise ValueError("Unfrozen paths")
    return {
        "run": 7507,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Both mappings of each requested name. Routed totals split into function and receipt. Function-only and isolated-channel diagnostics omit gate. Two models and eight style-paired contrasts.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
