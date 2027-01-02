"""R7528. Net gains from reader-specific calibration and prior corruption."""

import numpy as np
import rtm_repair_memocert_policy as p
from rtm_repair_memobind_score import exact, holm

io, PINS = p.io, p.PINS
DEST = p.file(7528, "score")
LOCK = "8d3fb7172eb49c56be26e631a9d6b11022a92d48abb8a7351622f9a8c94f29d9"
COMMIT = "54e9d162d0efb8246bffe5a5cc775e3cfaf7971d"


def evaluate(z):
    v, x, f, u, n = (z[k] for k in ("votes", "read", "fixed", "use", "follow"))
    if (
        any(
            t.shape != (2, 32, 2, 2, 2, 2, 2, 5)
            or t.dtype.kind != "i"
            or not np.isin(t, (-1, 0, 1)).all()
            for t in (v, x, f)
        )
        or u.shape != v.shape
        or u.dtype.kind != "b"
        or n.shape != v.shape[:-3]
        or n.dtype.kind != "b"
        or not (n.sum((1, 3, 4)) == 64).all()
        or (u & ~n[..., None, None, None]).any()
    ):
        raise ValueError("Invalid reader or source")
    slip = np.array([1, -1])[:, None, None]
    if not np.array_equal(v, np.where(u, x, slip)):
        raise ValueError("Invalid abstention")
    key = np.where(np.eye(2, dtype=bool)[:, :, None, None], [1, -1], slip[..., 0])
    points = 1 + v * key[..., None]
    axes = (1, 3, 4, 5, 6)
    lang = points.mean(axes) / 2
    acc = lang.mean(1)
    fixed = (1 + f * key[..., None]).mean((1, 2, 3, 4, 5, 6)) / 2
    count = u.sum(axes)
    follow = n[..., None, None, None]
    bylang = 0.75 + (follow * (x - slip) * key[..., None]).sum(axes) / 1024 * (
        count / 256
    )
    rnd = bylang.mean(1)
    restored = (v[..., 0] != v[..., 4]).sum((1, 2, 3, 4, 5, 6))
    valid = (
        (acc[:, 0] - fixed[:, 0] >= 0.01)
        & (acc[:, 0] - rnd[:, 0] >= 0.01)
        & (lang[..., 0] >= 0.75).all(1)
        & (acc[:, 3] >= fixed[:, 3])
        & (restored == 0)
    )
    pairs = points.sum((2, 3, 4, 5, 6)).reshape(2, 2, 16, 5).sum(1)
    diff = pairs[..., :1] - pairs[..., 1:3]
    adjusted = holm(np.apply_along_axis(exact, 1, diff) / 65536)
    passed = (
        (adjusted <= 0.05)
        & (diff.sum(1) / 2048 >= 0.02)
        & (lang[..., :1] > lang[..., 1:3]).all(1)
    )
    return {
        "language": lang,
        "accuracy": acc,
        "fixed": fixed,
        "random": rnd,
        "counts": count,
        "adjusted": adjusted,
        "valid": valid,
        "passed": passed,
        "restoredChanges": restored,
        "paired": diff,
    }


def report():
    if LOCK != PINS[7527]:
        raise ValueError("Changed decisions")
    return {
        "run": 7528,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "R7527 reader order. Counts out of 512 language conditions. Random selection from 256 language conditions where following the requested name would use memory. Compare wrong-past absolute accuracy to the constant q rule on the same corruption.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
