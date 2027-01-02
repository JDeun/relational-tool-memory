"""R7622. Replay a single confirmed record using only the R7611/7614 inputs."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memoprobe_verify import _features, _histories, _vote


def _select(margin):
    # Only observed records enter the selection. A zero signed difference
    # gives each possible recheck probability one half.
    return 1 + _vote(abs(margin[:, 0, :, None]) - abs(margin[:, 1, None, :]))


def _cosine(known, other, changed):
    mixed = (known + 0.5 * other) / 1.5
    return _vote(np.array([known, mixed, known if changed else mixed]))


def rebuild(d, x):
    old, margin = _features(d)
    useful = _select(margin)
    records = np.asarray(d["runs"])
    actions, full = np.asarray(x["actions"]), np.asarray(x["full"])
    if (
        records.shape != (32, 3, 3)
        or actions.shape != (2, 32, 8, 8, 8, 5, 5)
        or full.shape != (2, 32, 8, 8, 8, 5)
        or any(
            v.dtype.kind != "i" or not np.isin(v, (-1, 0, 1)).all()
            for v in (actions, full)
        )
    ):
        raise ValueError("Unexpected records or signed choices")
    pooled = actions.sum(2, dtype=np.int64)
    original = full.sum(2, dtype=np.int64)
    total = np.zeros((2, 3, 13), np.int64)
    for i, t in np.ndindex(32, 2):
        current = 2 * (i % 4) + t
        for cause, left, right in _histories(current):
            choose = np.full(13, useful[i, left, right], dtype=np.int64)
            choose[2] = 1
            choose[[3, 4, 12]] = old[i, left, right]
            for side, p in enumerate((choose, 2 - choose)):
                seen = [left, right]
                slot = seen[side]
                item = 4 * (i // 4) + slot // 2
                changed = records[item, side, 1 + slot % 2] != records[i, side, 1 + t]
                seen[side] = current
                a, b = seen
                solo = 3 + side
                blend = solo if changed else 1 + side
                estimates = pooled[:, i, a, b]
                votes = np.empty((2, 13), np.int64)
                votes[:, 0] = votes[:, 2] = votes[:, 3] = estimates[:, 0, solo]
                votes[:, 1] = votes[:, 4] = estimates[:, 0, blend]
                votes[:, 5:8] = estimates[:, 2:5, solo]
                known = margin[i, side, current]
                other = margin[i, 1 - side, seen[1 - side]]
                votes[:, 8:11] = 8 * _cosine(known, other, changed)
                votes[:, 11] = original[:, i, a, b, solo]
                votes[:, 12] = original[:, i, a, b, blend]
                total[:, cause] += (8 + (1 - 2 * t) * votes) * p
    # Per operator and world there are 1, 2 and 6 equiprobable histories
    # within their respective causes. Each cause retains a third of the mass.
    by_cause = total / (32 * 2 * 8 * 2 * 2 * np.array([1, 2, 6])[:, None])
    return useful, {"byCause": by_cause, "expected": by_cause.mean(axis=1)}


def verify(d, x, z, y):
    useful, result = rebuild(d, x)
    _check({"useful": z["useful"]}, {"useful": useful})
    _check({k: y[k] for k in result}, result)
    return result


def report():
    import rtm_repair_memoprobe_data as src
    import rtm_repair_memosingle_policy as p

    d = src.io.load(src.DEST, p.PINS[7611])
    x = src.io.load(src.file(7614, "policy"), p.PINS[7614])
    z = p.io.load(p.DEST, p.PINS[7620])
    y = p.io.load(p.file(7621, "score"), p.PINS[7621])
    return {
        "run": 7622,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (7611, 7614, 7620, 7621)],
        "layout": "Recompute both selection rules and replay thirteen methods across all three causes from the execution features, values and frozen display decisions.",
    }, verify(d, x, z, y)


if __name__ == "__main__":
    import rtm_repair_memosingle_policy as p

    p.io.save(p.file(7622, "verify"), *report())
