"""R7591. Exact selective trust tests, including a matched-use randomized control."""

import numpy as np
import rtm_repair_memorenew_policy as p
from rtm_repair_memoupdate_score import exact, holm

io, PINS = p.io, p.PINS
DEST = p.file(7591, "score")
LOCK = "78e1a61dbfdf41dfbd694fa0f81a659d73b89be66fe884c48cc5217afba5ab84"
COMMIT = "3c08746d6d71203f423f4bdb1f74cdd156ea539b"


def weights(z):
    n, d = map(int, z["coin"])
    plan = z["plan"].reshape(81, 7)
    mass = z["mass"].reshape(5, 2, 81)
    count = np.stack([mass @ (plan == i).astype(np.int64) for i in range(3)], axis=2)
    # Use Python integers after inserting the common randomization denominator.
    w = count.astype(object) * d
    w[:, :, :, 1] = count[:, :, :, 1].astype(object) * n
    w[:, :, 0, 1] += (d - n) * 20**8
    np.testing.assert_array_equal(w.sum(2), d * 20**8)
    w = w[..., [0, 1, 2, 3, 4, 5, 6, 0, 0, 0, 0]]
    used = w[:, :, 1:].sum((0, 2))
    np.testing.assert_array_equal(
        3 * used[0, 0] + used[1, 0], 3 * used[0, 1] + used[1, 1]
    )
    return w, np.asarray(used / (5 * d * 20**8), float)


def integrate(z):
    w, usage = weights(z)
    x = z["paths"][..., [0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 7]]
    den = 5 * 2 * 2 * 20**10 * int(z["coin"][1])
    total = np.zeros((2, 32, 8, 2, 11), object)
    conflict = np.zeros_like(total)
    right = np.zeros((2, 11), object)
    for rev in (0, 1):
        for a, b in np.ndindex(2, 2):
            mass = np.zeros((3, 11), object)
            for j, pair in enumerate(np.rint(20 * z["rates"]).astype(int).tolist()):
                l, r = pair[:: 1 - 2 * rev]
                mass += w[j, rev] * (l if a else 20 - l) * (r if b else 20 - r)
            for t in (0, 1):
                credit = 1 + (1 - 2 * t) * x[..., a ^ t, b ^ t, :, :].astype(int)
                part = (credit.astype(object) * mass).sum(-2)
                total[:, :, :, rev] += part
                if a != b:
                    conflict[:, :, :, rev] += part
            if a != b:
                # Source selection alone gives half credit for no preference.
                right[rev] += 2 * (2 * mass[1 + a] + mass[0])
    return total, conflict, usage, np.asarray(right / (den // 100 * 33), float), den


def compare(total, den):
    mix = 3 * total[..., 0, :] + total[..., 1, :]
    dif = mix[..., :1] - mix[..., 1:]
    lang = dif.reshape(2, 32, 2, 4, 10).sum((1, 3))
    style = dif.reshape(2, 2, 16, 8, 10).sum((1, 3))
    raw = np.apply_along_axis(exact, 1, style)
    adj = holm(raw)
    cut = np.array([1] * 6 + [4] * 4, dtype=object) * (4 * 256 * den)
    rev = (total[..., 1, 0] - total[..., 1, 6]).sum((1, 2))
    safe = 200 * rev >= -256 * den
    passed = (
        (adj <= 0.05) & (lang > 0).all(1) & (200 * style.sum(1) >= cut) & safe[:, None]
    )
    return {
        "language": np.asarray(lang / (4 * 128 * den), float),
        "p": raw,
        "adjusted": adj,
        "passed": passed,
        "safe": safe,
    }


def evaluate(z):
    v = z["paths"]
    if (
        v.shape != (2, 32, 8, 2, 2, 3, 8)
        or v.dtype.kind != "i"
        or not np.isin(v, (-1, 0, 1)).all()
        or not np.array_equal(z["rates"], p.RATES)
        or not np.array_equal(z["methods"], p.METHODS)
        or not np.array_equal(z["groups"], np.arange(32).reshape(4, 8).T)
    ):
        raise ValueError("Changed panel")
    mass = p.pmf()
    for k, t in dict(mass=mass, **p.rule(mass)).items():
        np.testing.assert_array_equal(z[k], t)
    total, bad, usage, right, den = integrate(z)
    expected = np.asarray(total.sum((1, 2)) / (den * 256), float)
    conflict = np.asarray(bad.sum((1, 2)) / ((den // 100) * 33 * 256), float)
    # The sign law is identical in each group. Each item appears seven times.
    folds = np.stack(
        [
            np.asarray(np.delete(total, g, axis=1).sum((1, 2)) / (den * 28 * 8), float)
            for g in z["groups"]
        ]
    )
    np.testing.assert_allclose(folds.mean(0), expected, rtol=0, atol=1e-12)
    return dict(
        expected=expected,
        conflict=conflict,
        mix=0.75 * expected[:, 0] + 0.25 * expected[:, 1],
        usage=usage,
        source=right,
        folds=folds,
        **compare(total, den),
    )


def report():
    if LOCK != PINS[7590]:
        raise ValueError("Changed actions")
    return {
        "run": 7591,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, stable or reversed source rates and eleven methods. Usage by environment and method. Source choice conditional on one error with half credit for ties.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
