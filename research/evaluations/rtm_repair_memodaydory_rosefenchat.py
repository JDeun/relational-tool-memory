"""Value of one remaining probe. Fractions and independent tensor expansion."""

import json
from fractions import Fraction as F
from itertools import product

import numpy as np

SEEDS = range(151101001, 151101005)
# Four observations 00,01,10,11. Last two dimensions are the branch and truth.
UNIT = np.array(
    [[[50, 9], [80, 24]], [[30, 15], [0, 0]], [[30, 15], [0, 0]], [[18, 25], [48, 40]]],
    float,
)
COEF = np.einsum("iax,jby->ijxyab", UNIT, UNIT).reshape(16, 4, 4)


def mass(x, y, z, t=1):
    return np.stack([t - x - y + z, y - z, x - z, z], axis=-1)


def expand(p):
    return (p @ COEF.reshape(64, 4).T).reshape(-1, 16, 4)


def best(values):
    # Pairs are coded as 00,01,10,11 in increasing order.
    return np.argmax(values, axis=-1)


def separate(values):
    x = values[..., 2] + values[..., 3] > values[..., 0] + values[..., 1]
    y = values[..., 1] + values[..., 3] > values[..., 0] + values[..., 2]
    return 2 * x + y


def contrasts(x, y, z, t=1):
    return 7 * t - 15 * x, 7 * t - 15 * y, 49 * t - 105 * (x + y) + 225 * z


def surplus(m, n, k):
    # 192^2 times the improvement over always choosing 00.
    def one(m):
        return np.maximum(64 * m - 2 * k, 0) + 2 * np.maximum(16 * m + 2 * k, 0)

    joint = np.maximum(
        np.maximum(32 * np.maximum(m, n) - 2 * k, 32 * (m + n) - 3 * k), 0
    )
    return one(m) + one(n) + joint


def classify(m, n, k, i, j, split=False):
    # i,j are target observations, 0=00, 1,2=mismatch, 3=11.
    def vote(m, other):
        if split:
            return (
                np.where(
                    other == 0,
                    80 * m - 3 * k,
                    np.where(other == 3, 64 * m - 3 * k, 24 * m + 3 * k),
                )
                > 0
            )
        return np.where(other == 0, 64 * m - 2 * k, 16 * m + 2 * k) > 0

    ans = 2 * ((i == 3) & vote(m, j)) + ((j == 3) & vote(n, i))
    if split:
        return ans
    b = 32 * n - 2 * k
    a = 32 * m - 2 * k
    c = 32 * (m + n) - 3 * k
    pick = np.where(
        (c > 0) & (c > b) & (c > a),
        3,
        np.where((a > 0) & (a > b), 2, np.where(b > 0, 1, 0)),
    )
    return np.where((i == 3) & (j == 3), pick, ans)


def probe(w, u):
    # The mismatch symbol covers both orders.
    def event(reply):
        a = []
        for r, q in ((F(1, 10), 1 - w), (F(9, 10), w)):
            L = r * (104, 88, 0)[u]
            T = (1 - r) * (59, 43, 90)[u]
            if reply is not None:
                L *= F(7 if reply else 1, 8)
                T *= F(1 if reply else 7, 8)
            a.append((L + T) * q / 192)
        return (sum(a), F(1, 20) + F(9, 10) * a[1] / sum(a))

    scale = lambda x: (1 + 8 * x) / 10
    g = lambda x: F(2, 3) + max(F(0), 7 - 15 * x) / 192
    p, w0 = event(None)
    d, s = event(False)
    e, t = event(True)
    assert d + e == p and (d * s + e * t) / p == w0
    a, b, r = scale(s), scale(t), scale(w0)
    return {
        "mass": p,
        "prior": w0,
        "follow": e / p,
        "low": a,
        "high": b,
        "rate": r,
        "variance": d * e * (b - a) ** 2 / p**2,
        "gain": (d * g(a) + e * g(b)) / p - g(r),
        "base": g(r),
        "no": s,
        "yes": t,
    }


def witness():
    path = ((2, 1, 1, 0), (1, 2, 0, 1), (0, 1, 0, 1), (2, 0, 1, 1), (1, 2, 0, 1))
    w = [F(1, 2), F(1, 2)]
    p = F(1)
    gaps = []
    for a, b, j, v in path:
        r = [probe(w[0], a), probe(w[1], b)]
        gap = r[j]["variance"] - r[1 - j]["variance"]
        assert gap > 0
        gaps.append(gap)
        p *= r[0]["mass"] * r[1]["mass"] * (r[j]["follow"] if v else 1 - r[j]["follow"])
        w[j] = r[j]["yes" if v else "no"]
        w[1 - j] = r[1 - j]["prior"]
    x = probe(w[0], 0)
    y = probe(w[1], 1)
    q = p * x["mass"] * y["mass"]
    assert x["variance"] > y["variance"] and y["low"] < F(7, 15) < x["low"] < y["high"]
    assert x["gain"] == 0 and y["gain"] > 0
    left = (x["base"] + x["gain"]) * y["base"]
    right = x["base"] * (y["base"] + y["gain"])
    return {
        "past": p,
        "reachable": q,
        "w": w,
        "x": x,
        "y": y,
        "strict": gaps,
        "left": left,
        "right": right,
        "delta": right - left,
        "weighted": q * (right - left),
    }


def check(seed):
    raw = np.random.default_rng(seed).exponential(size=(16384, 4))
    p = raw / raw.sum(1, keepdims=True)
    x = p[:, 2] + p[:, 3]
    y = p[:, 1] + p[:, 3]
    z = p[:, 3]
    values = expand(p)
    ref = values.max(-1).sum(1) / 192**2
    m, n, k = contrasts(x, y, z)
    expected = 4 / 9 + surplus(m, n, k) / 192**2
    norm = float(np.max(abs(values.sum((1, 2)) / 192**2 - 1)))
    err = float(np.max(abs(ref - expected)))
    assert max(norm, err) < 2.0e-13
    for split, fn in ((False, best), (True, separate)):
        got = np.stack(
            [classify(m, n, k, i, j, split) for i, j in product(range(4), repeat=2)],
            axis=1,
        )
        np.testing.assert_array_equal(got, fn(values))
    swapped = 4 / 9 + surplus(n, m, k) / 192**2
    np.testing.assert_allclose(swapped, expected, atol=2.0e-13, rtol=0)
    return [
        len(x),
        norm,
        err,
        int(np.any(best(values) != separate(values), axis=1).sum()),
    ]


def study(seeds):
    return {
        "example": json.loads(json.dumps(witness(), default=str)),
        "checks": [check(s) for s in seeds],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
