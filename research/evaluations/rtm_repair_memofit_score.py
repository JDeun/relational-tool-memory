"""R7600. Score the disjoint audit rotations with one decision per observation."""

import numpy as np
import rtm_repair_memofit_policy as p
from rtm_repair_memobind_score import holm

io, PINS, src = p.io, p.PINS, p.src
DEST = src.file(7600, "score")
LOCK = "1f697a3a3302dec892ade2af7652a8d3a7880ecd330e9c38147a109224cf65df"
COMMIT = "0b11df1c03cd2baed72c0f5879f2744cde185f58"
DEN = 4 * 5 * 20**10


def weights():
    out = np.zeros((2, 2, 2, 81), np.int64)
    mass = p.audit.pmf().reshape(5, 2, 81)
    for j, (l, r) in enumerate(np.rint(20 * p.RATES).astype(int)):
        for s, (a, b) in enumerate(((l, r), (r, l))):
            out[s] += np.outer([20 - a, a], [20 - b, b])[..., None] * mass[j, s]
    np.testing.assert_array_equal(out.sum((1, 2, 3)), DEN // 4)
    return out


def pick(x, g):
    # Row axes are model, pair, prompt, observed rules, action.
    return np.take_along_axis(x, g.transpose(1, 2, 3, 0)[None, :, None], axis=-1)


def variants(z):
    a = z["actions"]
    g = z["gate"]
    if (
        a.shape != (2, 32, 8, 2, 2, 5, 6)
        or g.shape != (81, 32, 2, 2, 3)
        or not np.array_equal(z["methods"], p.METHODS)
        or not np.array_equal(z["rates"], p.RATES)
        or not np.array_equal(z["groups"], np.arange(32).reshape(4, 8).T)
        or not np.isin(a, (-1, 0, 1)).all()
        or not np.isin(g, np.arange(5)).all()
    ):
        raise ValueError("Changed fit plan")
    fit, audit, only = g.transpose(4, 0, 1, 2, 3)
    primary = pick(a[..., 0], fit)
    fixed = [np.broadcast_to(a[..., i, 0, None], primary.shape) for i in (3, 4, 0)]
    hard = np.broadcast_to(
        z["weighted"].transpose(1, 2, 3, 0)[None, :, None], primary.shape
    )
    return np.stack(
        [
            primary,
            pick(a[..., 0], audit),
            pick(a[..., 0], only),
            *fixed,
            *[pick(a[..., i], fit) for i in (1, 2, 3, 4)],
            pick(a[..., 4], audit),
            hard,
            pick(a[..., 5], fit),
            pick(a[..., 5], audit),
        ],
        -1,
    )


def integrate(x, slip=False):
    # Both truths have the same prior. An observation under the other
    # truth has the complementary pair of errors.
    w = weights()
    total = np.zeros((*x.shape[:3], 2, x.shape[-1]), np.int64)
    one = np.zeros_like(total)
    for t in (0, 1):
        truth = 1 - 2 * t
        if slip:
            truth = np.array(
                [
                    truth if m == k else 1 - 2 * s
                    for l, m, k, s in np.ndindex(2, 2, 2, 2)
                ],
                np.int8,
            )[None, None, :, None, None]
        for a, b in np.ndindex(2, 2):
            debit = 1 + truth * x[:, :, :, a, b]
            value = np.einsum("mijhk,sh->mijsk", debit, w[:, a ^ t, b ^ t])
            total += value
            if a != b:
                one += value
    return total, one


def aggregate(points):
    return points.sum(axis=(1, 2)) / (DEN * points.shape[1] * points.shape[2])


def decision(points):
    mix = 3 * points[..., 0, :] + points[..., 1, :]
    diff = mix[..., :1] - mix[..., 1:12]
    language = diff.reshape(2, 32, 2, 4, 11).sum((1, 3))
    style = diff.reshape(2, 2, 16, 8, 11).sum((1, 3))
    signs = 1 - 2 * ((np.arange(65536)[:, None] >> np.arange(16)) & 1)
    null = signs @ style.transpose(1, 0, 2).reshape(16, 22)
    raw = (abs(null) >= abs(style.sum(1)).reshape(1, 22)).mean(0).reshape(2, 11)
    adjusted = holm(raw)
    unit = 4 * 256 * DEN
    threshold = (unit // 200) * np.array([1] * 5 + [4] * 6)
    safety = (points[..., 1, 0] - points[..., 1, 5]).sum((1, 2)) >= -(256 * DEN // 200)
    final = (mix[..., 12] - mix[..., 13]).sum((1, 2)) >= -(unit // 200)
    ok = (
        (adjusted <= 0.05)
        & (language > 0).all(1)
        & (style.sum(1) >= threshold)
        & (safety & final)[:, None]
    )
    return {
        "p": raw,
        "adjusted": adjusted,
        "language": language / (unit // 2),
        "safe": safety,
        "preserve": final,
        "passed": ok,
    }


def evaluate(z):
    y = variants(z)
    points, bad = integrate(y)
    expected = aggregate(points)
    conflict = bad.sum((1, 2)) / (256 * (DEN // 100) * 33)
    # Every operator contributes seven times and is excluded from its own fold.
    folds = np.stack([aggregate(np.delete(points, g, axis=1)) for g in z["groups"]])
    np.testing.assert_allclose(folds.mean(0), expected, rtol=0, atol=1e-12)
    mix = (3 * expected[:, 0] + expected[:, 1]) / 4
    g = z["gate"][..., 0]
    routed = np.stack([pick(z["routed"][..., k], g) for k in range(2)], -1)
    all_items = aggregate(integrate(routed, True)[0])
    # No-error cases still integrate over the audit histories.
    w = weights().sum((1, 2))
    clean = np.zeros((2, 2, 14))
    use = np.zeros((2, 5))
    for t in (0, 1):
        credit = 1 + (1 - 2 * t) * y[:, :, :, t, t].astype(np.int64)
        clean += np.einsum("mijhk,sh->msk", credit, w) / (256 * DEN)
        for a, b in np.ndindex(2, 2):
            count = (g[:, :, a, b, None] == np.arange(5)).sum(1)
            use += weights()[:, a ^ t, b ^ t] @ count / (32 * (DEN // 2))
    np.testing.assert_allclose(use.sum(1), 1)
    return dict(
        expected=expected,
        conflict=conflict,
        mix=mix,
        folds=folds,
        clean=clean,
        usage=use,
        routed=all_items,
        **decision(points),
    )


def report():
    if LOCK != PINS[7599]:
        raise ValueError("Changed choices")
    return {
        "run": 7600,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, stable/reversed and fourteen readings in R7599 order. Usage by environment and five actions. Clean forces two good records. Routed uses both alias requests, displacement and full.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
