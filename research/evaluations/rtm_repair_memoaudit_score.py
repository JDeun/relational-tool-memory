"""R7573. Compare informative, reversed and omitted source audit signs."""

from math import comb

import numpy as np
import rtm_repair_memoaudit_policy as p
from rtm_repair_memobind_score import holm

io, PINS = p.io, p.PINS
LOCK = "a09afabe75c5e8d9c2f72d5536d7863ef9bcbc8ca5bc1e51c93b2400b726fdc2"
COMMIT = "262b1b89e328a942c32ac0f8c680013d363fb28b"
DEST = p.file(7573, "score")
DEN = 5 * 2 * 2 * 20**10


def counts(l, r):
    def law(k):
        return np.array(
            [comb(4, i) * k**i * (20 - k) ** (4 - i) for i in range(5)], np.int64
        )

    diff = np.convolve(law(int(l)), law(int(r))[::-1])
    sign = np.array([diff[4], diff[:4].sum(), diff[5:].sum()])
    if sign.sum() != 20**8:
        raise ValueError("Incomplete audit")
    return sign


def integrate(paths, rates):
    # Sum all audit outcomes and the two live record errors in integer units.
    points = np.zeros((2, 32, 8, 2, 8), np.int64)
    conflict = np.zeros_like(points)
    for l, r in np.rint(rates * 20).astype(int):
        signal = counts(l, r)
        for a, b, truth in np.ndindex(2, 2, 2):
            credit = 1 + (1 - 2 * truth) * paths[..., a, b, :, :].astype(np.int64)
            after = np.einsum("mijsk,s->mijk", credit, signal)

            def mass(left, right, a=a, b=b, truth=truth):
                return (left if a != truth else 20 - left) * (
                    right if b != truth else 20 - right
                )

            contribution = (
                after[..., None, :] * np.array([mass(l, r), mass(r, l)])[:, None]
            )
            points += contribution
            if a != b:
                conflict += contribution
    return points, conflict


def contrasts(points):
    delta = points[..., :1] - points[..., 1:]
    lang = delta.reshape(2, 32, 2, 4, 7).sum((1, 3))
    style = delta.reshape(2, 2, 16, 8, 7).sum((1, 3))
    signs = 1 - 2 * ((np.arange(65536)[:, None] >> np.arange(16)) & 1)
    flips = signs @ style.transpose(1, 0, 2).reshape(16, 14)
    raw = (abs(flips) >= abs(style.sum(1)).reshape(1, 14)).mean(0).reshape(2, 7)
    adj = holm(raw)
    cut = np.array([2, 2, 2, 1, 2, 2, 2]) * 256 * DEN
    passed = (adj <= 0.05) & (lang > 0).all(1) & (100 * style.sum(1) >= cut)
    return {
        "p": raw,
        "adjusted": adj,
        "passed": passed,
        "language": lang / (128 * DEN),
        "paired": style,
    }


def evaluate(z):
    v = z["paths"]
    if (
        v.shape != (2, 32, 8, 2, 2, 3, 8)
        or v.dtype.kind != "i"
        or not np.isin(v, (-1, 0, 1)).all()
        or not np.array_equal(z["groups"], np.arange(32).reshape(4, 8).T)
        or not np.array_equal(z["rates"], p.RATES)
        or not np.array_equal(z["methods"], p.METHODS)
        or (v[..., 4] != v[..., 0, 0, None]).any()
    ):
        raise ValueError("Changed audit plan")
    points, bad = integrate(v, z["rates"])
    # Every item is tested seven times. Its audit-sign distribution is the
    # same on all seven folds because it uses only the two source error rates.
    expected = points.sum((1, 2)) / (256 * DEN)
    conflict = bad.sum((1, 2)) / (256 * (DEN // 100) * 33)
    folds = np.stack(
        [np.delete(points, g, axis=1).mean((1, 2)) / DEN for g in z["groups"]]
    )
    np.testing.assert_allclose(folds.mean(0), expected, rtol=0, atol=1e-12)
    diff = (points[..., 0] - points[..., 4]).sum((1, 2))
    gap = diff[:, 0] - diff[:, 1]
    root = np.divide(diff[:, 0], gap, out=np.zeros(2), where=gap != 0)
    np.testing.assert_allclose(conflict[..., 4], 0.5, rtol=0, atol=1e-12)
    return dict(
        expected=expected,
        conflict=conflict,
        folds=folds,
        gain=diff / (256 * DEN),
        root=root,
        inRange=(gap != 0) & (root >= 0) & (root <= 1),
        flat=(gap == 0),
        **contrasts(points[..., 0, :]),
    )


def report():
    if LOCK != PINS[7572]:
        raise ValueError("Changed choices")
    return {
        "run": 7573,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, stable/reversed, eight methods. Conflict conditional on exactly one bad. Gain vs hidden audit. root is meaningful only inRange.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
