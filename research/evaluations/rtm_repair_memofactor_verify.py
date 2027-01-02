"""R7691. Independent one-display interaction and response checks."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memoaux_verify import _cosine
from rtm_repair_memonumeric_verify import _numeric_first

_ROWS = np.array(list(np.ndindex(64, 2, 2, 2, 2)))
_WORLDS = np.array(list(np.ndindex(2, 2)))


def _values(a, shape):
    x = np.asarray(a)
    if x.shape != shape or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError("Malformed factor trace")
    return x.astype(np.float64, copy=False)


def _interaction(row, off, start):
    both, a, b = row[start : start + 3]
    return both - a - b + off


def decisions(d, raw):
    if len(raw) != 2:
        raise ValueError("Expected two captures")
    if "rows" in d:
        np.testing.assert_array_equal(d["rows"], _ROWS)
    if "worlds" in d:
        np.testing.assert_array_equal(d["worlds"], _WORLDS)
    item, _, lf, rf, rev = _ROWS.T
    # Features precede all display flips. The side heads already see the
    # displayed left and right candidates, but not the final answer reversal.
    orientation = 1 - 2 * (lf ^ rf ^ rev)
    answer = 1 - 2 * rev
    priority = _numeric_first(d)[item].T * orientation
    direct = _cosine(d["testPhi"])[item].T * orientation
    vote = np.empty((2, 4, 1024, 20), np.int8)
    for model, r in enumerate(raw):
        base = _values(r["off"], (1024, 2))
        off = base[:, 0] - base[:, 1]
        x = _values(r["logits"], (4, 19, 1024, 2))
        gap = x[..., 0] - x[..., 1]
        side = _values(r["sideLogit"], (4, 2, 1024, 2))
        belief = np.tanh(side / 2)
        product = belief[..., 0] * belief[..., 1] * answer
        for world in range(4):
            row = gap[world]
            all_old, left, right = row[:3]
            all_new, new_left, new_right = row[6:9]

            scores = np.column_stack(
                (
                    _interaction(row, off, 0),
                    all_old,
                    all_old - off,
                    left + right - 2 * off,
                    left,
                    right,
                    off,
                    _interaction(row, off, 3),
                    row[12],
                    priority[world],
                    direct[world],
                    product[world, 0],
                    _interaction(row, off, 14),
                    _interaction(row, off, 6),
                    all_new,
                    all_new - off,
                    new_left + new_right - 2 * off,
                    _interaction(row, off, 9),
                    row[13],
                    product[world, 1],
                )
            )
            if not np.isfinite(scores).all():
                raise ValueError("Nonfinite single-display score")
            vote[model, world] = np.where(abs(scores) <= 1e-12, 0, np.sign(scores))
    return vote


def recount(vote):
    if (
        vote.shape != (2, 4, 1024, 20)
        or vote.dtype.kind != "i"
        or not np.isin(vote, (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid individual choices")
    # Retain each answer's half-points. Compare reversed votes only after
    # tallying all 4096 display decisions per reader.
    earned = np.zeros((2, 16, 2, 20), dtype=np.int64)
    for world, (a, b) in enumerate(_WORLDS):
        for offset, (_, lang, lf, rf, reverse) in enumerate(_ROWS[:16]):
            sign = 1 if ((a ^ lf) == (b ^ rf)) != bool(reverse) else -1
            credit = 1 + sign * vote[:, world, offset::16]
            earned[:, :, lang] += credit.reshape(2, 16, 4, 20).sum(2)
    overall = earned.sum((1, 2)) / (2 * 4096)
    groups = earned.sum(2) / (2 * 256)
    language = earned.sum(1) / (2 * 2048)
    mismatch = (vote[:, :, ::2] + vote[:, :, 1::2]) != 0
    return {
        "overall": overall,
        "groups": groups,
        "language": language,
        "disagree": mismatch.mean((1, 2)),
    }


def verify(d, raw, z, y):
    vote = decisions(d, raw)
    if np.asarray(z["vote"]).dtype != np.int8:
        raise ValueError("Expected signed byte choices")
    _check({"vote": z["vote"]}, {"vote": vote})
    result = recount(vote)
    _check({k: y[k] for k in result}, result)
    return result


def report():
    import rtm_repair_memofactor_data as src

    io, pins = src.io, src.PINS
    d = io.load(src.DEST, pins[7686])
    raw = [io.load(src.file(n, m), pins[n]) for n, m in enumerate(src.MODELS, 7687)]
    z = io.load(src.file(7689, "policy"), pins[7689])
    y = io.load(src.file(7690, "score"), pins[7690])
    return {
        "run": 7691,
        "registration": src.REG,
        "sources": [pins[n] for n in range(7686, 7691)],
        "layout": "Reconstruct twenty single-display scores. Check direct and side orientations, half-point tallies for every language and family, and disagreement after answer reversal.",
    }, verify(d, raw, z, y)


if __name__ == "__main__":
    import rtm_repair_memofactor_data as src

    src.io.save(src.file(7691, "verify"), *report())
