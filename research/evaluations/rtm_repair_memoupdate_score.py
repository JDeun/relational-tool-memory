"""R7576. Test old, renewed and pooled audit evidence over the same actions."""

from bisect import bisect_left, bisect_right

import numpy as np
import rtm_repair_memoupdate_policy as p
from rtm_repair_memobind_score import holm

io, PINS = p.io, p.PINS
DEST = p.file(7576, "score")
LOCK = "bd3389d1bdf3bb253299113383b0d512eeecb6daccb6e72f3788b76781d0cf4f"
COMMIT = "262b1b89e328a942c32ac0f8c680013d363fb28b"
DEN = 5 * 2 * 2 * 20**14


def integrate(z):
    # Sum over the four audit-count dimensions before adding live errors.
    plan, mass = z["plan"], z["mass"]
    by_sign = np.stack(
        [
            mass.reshape(10, -1) @ (plan.reshape(-1, 5) == k).astype(np.int64)
            for k in range(3)
        ],
        1,
    ).reshape(5, 2, 3, 5)
    np.testing.assert_array_equal(by_sign.sum(2), 20**12)
    weights = np.zeros((2, 2, 2, 3, 5), object)
    for i, (p0, p1) in enumerate(np.rint(z["rates"] * 20).astype(int).tolist()):
        for shift, (l, r) in enumerate(((p0, p1), (p1, p0))):
            for a, b in np.ndindex(2, 2):
                n = (l if a else 20 - l) * (r if b else 20 - r)
                weights[shift, a, b] += by_sign[i, shift].astype(object) * n
    np.testing.assert_array_equal(weights.sum((1, 2, 3)), 5 * 20**14)
    points = np.zeros((2, 32, 8, 2, 8, 5), object)
    conflict = np.zeros_like(points)
    for t, a, b in np.ndindex(2, 2, 2):
        votes = z["paths"][..., t ^ a, t ^ b, :, :]
        credit = 1 + (1 - 2 * t) * votes.astype(int)
        for shift in range(2):
            tmp = credit.swapaxes(-1, -2).astype(object) @ weights[shift, a, b]
            points[:, :, :, shift] += tmp
            if a != b:
                conflict[:, :, :, shift] += tmp
    return points, conflict


def exact(row):
    # Work in Python integers throughout, including at probability mass ties.
    def sums(values):
        choices = [0]
        for v in values:
            choices = [d + int(v) * s for d in choices for s in (1, -1)]
        return choices

    cut = abs(sum(int(x) for x in row))
    if not cut:
        return 1.0
    right = sorted(sums(row[8:]))
    return (
        sum(
            bisect_right(right, -cut - a) + 256 - bisect_left(right, cut - a)
            for a in sums(row[:8])
        )
        / 65536
    )


def contrast(points):
    mix = 3 * points[:, :, :, 0] + points[:, :, :, 1]
    main = mix[..., 0, 0, None]
    controls = np.concatenate(
        [mix[..., 0, 1:], mix[..., 0][..., [1, 2, 3, 5, 6, 7]]], -1
    )
    diff = main - controls
    lang = diff.reshape(2, 32, 2, 4, 10).sum((1, 3))
    style = diff.reshape(2, 2, 16, 8, 10).sum((1, 3))
    raw = np.apply_along_axis(exact, 1, style)
    adj = holm(raw)
    threshold = np.array([1] * 4 + [4] * 6, dtype=object) * (4 * 256 * DEN)
    passed = (adj <= 0.05) & (lang > 0).all(1) & (200 * style.sum(1) >= threshold)
    rev = points[:, :, :, 1, 0]
    gain = (rev[..., 0] - rev[..., 1]).sum((1, 2))
    passed[:, :4] &= (100 * gain >= 256 * DEN)[:, None]
    return {
        "language": np.asarray(lang / (4 * 128 * DEN), float),
        "p": raw,
        "adjusted": adj,
        "passed": passed,
    }


def evaluate(z):
    x = z["paths"]
    if (
        x.shape != (2, 32, 8, 2, 2, 3, 8)
        or x.dtype.kind != "i"
        or not np.isin(x, (-1, 0, 1)).all()
        or not np.array_equal(z["options"], p.OPTIONS)
        or not np.array_equal(z["rates"], p.RATES)
        or not np.array_equal(z["groups"], p.groups())
        or not np.array_equal(z["mass"], p.prior_counts())
        or not np.array_equal(z["plan"], p.rule(z["mass"])[0])
    ):
        raise ValueError("Changed audit plan")
    # Every operator is held out in exactly 26 of the 32 rotations. The
    # count law depends on the rates, not on which operators were checked.
    np.testing.assert_array_equal(np.bincount(z["groups"].flatten()), 6)
    points, one = integrate(z)
    rates = np.asarray(points.sum((1, 2)) / (DEN * 256), float)
    conflict = np.asarray(one.sum((1, 2)) / (DEN * 256 // 100 * 33), float)
    return dict(
        expected=rates,
        conflict=conflict,
        mixed=0.75 * rates[:, 0] + 0.25 * rates[:, 1],
        even=rates.mean(1),
        **contrast(points),
    )


def report():
    if LOCK != PINS[7575]:
        raise ValueError("Changed decisions")
    return {
        "run": 7576,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, stable or reversed, reader, update policy. Mixtures use 25 or 50 percent reversal. Four evidence tests followed by six readout comparisons.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
