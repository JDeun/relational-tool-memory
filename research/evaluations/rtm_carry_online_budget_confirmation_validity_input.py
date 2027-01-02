"""R5600. Exact old-rule validity on a finite family of noisy checks."""

import json
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_cross_read as read

REG = "d830ff9b52a499cbd542480899e2835606e98a0a"
ROOT = Path(__file__).resolve().parents[1] / "results"
DEST = ROOT / "rtm-autoresearch-5600-confirmation-validity-input.npz"
PREVIOUS = ROOT / "rtm-autoresearch-5575-confirmation-cross-input.npz"
CAL = (
    "68a2d8a305a310b2218a414d209876f2b5259268ecf3408cfa707b20c5bdb557",
    "80bf6f37a9f97b0a61bebe040f99bb5c0b28cfea6744ce5e8365e44589c5d286",
)
LEVELS = ((65, 75), (65, 50), (80, 90), (80, 50))
BITS = np.array(list(product((0, 1), repeat=4)), dtype=np.int64).T


def evidence(r, q, first, second):
    # Compute only from observed replies, without the old bit or the true current bit.
    a = r if first else 100 - r
    b = q if second else 100 - q
    return Fraction(a * b, a * b + (100 - a) * (100 - b))


def worlds(r, q):
    if not 50 <= r < 100 or not 50 <= q < 100:
        raise ValueError("Invalid reliability")
    weight = []
    forecasts = []
    for _, c, i, j in BITS.T.tolist():
        w = Fraction((r if i == c else 100 - r) * (q if j == c else 100 - q), 40000)
        weight.append(w)
        replies = [j, 1 - j]
        replies.append(1 - replies[-1])
        forecasts.append(
            [evidence(r, 50, i, 0), *(evidence(r, q, i, a) for a in replies)]
        )
    assert sum(weight) == 1
    return np.array(weight, float), np.array(forecasts, float).T


def rows(e, v):
    if not (
        np.isin(e, [0, 1]).all()
        and ((0 <= v) & (v <= 1)).all()
        and e.shape == v.shape[-1:]
    ):
        raise ValueError("Invalid observations")
    x = np.zeros((*v.shape, 2, 8))
    x[..., 0, 0] = 1.0
    x[..., 0, 4] = 0.25 + 0.5 * e
    x[..., 0, 7] = 0.5
    x[..., 1, 1] = 2 * v - 1
    return x


def actual(x):
    e = 2 * (x[..., 0, 4:7].sum(-1) - 0.25)
    v = (x[..., 1, 1] + 1) / 2
    return e * v + (1 - e) * (1 - v)


def validate(w, v, x):
    e, c, r, q = BITS
    s = (c == e).astype(float)
    t = e * v + (1 - e) * (1 - v)
    np.testing.assert_allclose(w.sum(1), 1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual(x), t, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(x[:, 1], x[:, 3])
    np.testing.assert_array_equal(x[1::2, 0], x[1::2, 1])
    errors = []
    for i, wt in enumerate(w):
        for j in (0, 1):
            for groups, expected in (
                (e, 0.5 + 0 * e),
                (2 * r + q, 0.5 + 0 * e),
                (4 * e + 2 * r + (q if j else 0), t[i, j]),
            ):
                for k in np.unique(groups):
                    take = groups == k
                    mean = np.average(s[take], weights=wt[take])
                    errors.append(float(abs(expected[take] - mean).max()))
    assert max(errors) < 1e-12
    risk = ((t[:, :2] - s) ** 2 * w[:, None]).sum(-1)
    noise = (t[:, :2] * (1 - t[:, :2]) * w[:, None]).sum(-1)
    np.testing.assert_allclose(risk, noise, atol=1e-12, rtol=0)
    for keep, condition in ((True, (e == r) & (e != q)), (False, (e != r) & (e == q))):
        assert ((t[2, 0, condition] > 0.5) == keep).all()
        assert ((t[2, 1, condition] < 0.5) == keep).all()
    return s, t, risk, max(errors)


def generate():
    w, v = map(np.stack, zip(*(worlds(*p) for p in LEVELS), strict=True))
    x = rows(BITS[0], v)
    label, target, risk, error = validate(w, v, x)
    _, writers, hashes, legacy, check = read.read_inputs(PREVIOUS)
    scales = []
    for name, digest in zip(("qwen", "gemma"), CAL, strict=True):
        path = ROOT / (read.basename(name) + "-calibration.json")
        assert read.sha(path) == digest
        scales.append(json.loads(path.read_text())["scale"])
    print("Bayes", risk.tolist(), "error", error)
    return read.write_arrays(
        DEST,
        run=5600,
        registration=REG,
        source=read.LOCK,
        x=x.reshape(-1, 2, 8),
        w=writers.numpy(),
        weights=np.array(hashes),
        legacy=legacy.numpy(),
        check=check,
        scales=np.array(scales),
        calibration=CAL,
        target=target,
        labels=label,
        bits=BITS,
        mass=w,
        v=v,
        risk=risk,
        error=error,
        levels=LEVELS,
        stages=["initial", "added", "corrupted", "restored"],
        axes="condition stage world record feature",
        bitOrder=["E", "C", "R", "Q"],
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(generate())
