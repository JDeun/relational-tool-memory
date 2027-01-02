"""KNOT. Separate request selection from belief values in two memory slots."""

import json
import math
import sys
from fractions import Fraction as F
from itertools import permutations
from pathlib import Path

RATES = (F(1, 5), F(1, 2), F(4, 5))
COUNTS = (0, 2, 4, 8)
ARMS = ("key", "direct", "cue", "positive", "count")
HALF = F(1, 2)


def fit(histogram=(31, 38, 31)):
    """Recover support masses from E[r/2] and P(r=2) for two requests."""
    if (
        len(histogram) != 3
        or any(type(h) is not int or h < 0 for h in histogram)
        or sum(histogram) == 0
    ):
        raise ValueError("Expected counts of groups with zero, one or two hits")
    _, one, two = histogram
    mean = F(one + 2 * two, 2 * sum(histogram))
    square = F(two, sum(histogram))
    masses = []
    for t in RATES:
        a, b = (v for v in RATES if v != t)
        masses.append((square - (a + b) * mean + a * b) / ((t - a) * (t - b)))
    if min(masses) < 0 or sum(masses) != 1:
        raise ValueError("Unsupported moments")
    return tuple(masses)


def predict_rate(n, r, masses):
    weights = [
        c * t**r * (1 - t) ** (n - r) for c, t in zip(masses, RATES, strict=True)
    ]
    return sum(w * t for w, t in zip(weights, RATES, strict=True)) / sum(weights)


def design():
    for n in COUNTS:
        for a, b in permutations(range(1, 9), 2):
            for r in range(n + 1):
                for x in (0, 1):
                    yield a, b, n, r, x


def gate(rate, j, x):
    """Exact direct odds after a cue with likelihood ratio three."""
    t = rate if j else 1 - rate
    return 3 * t / (1 + 2 * t) if x else t / (3 - 2 * t)


def read(rate, j, x, m):
    """Two marker keys, one query and location/effect values. No outside logits."""
    query = (math.sqrt(2), math.sqrt(2) * (2 * x - 1))
    keys = [
        (math.log(rate if s == j else 1 - rate), (2 * s - 1) * math.log(3) / 2)
        for s in (0, 1)
    ]
    values = ((0, float(m[0])), (1, float(m[1])))
    scores = [
        sum(a * b for a, b in zip(query, k, strict=True)) / math.sqrt(2) for k in keys
    ]
    exps = [math.exp(v - max(scores)) for v in scores]
    return tuple(
        sum(w * v for w, v in zip(exps, col, strict=True)) / sum(exps)
        for col in zip(*values, strict=True)
    )


def choose(p, m):
    # Variance reduction for a quarter-error binary channel.
    def gain(s, w):
        return (2 * w * s * (1 - s)) ** 2 / ((1 + 2 * s) * (3 - 2 * s))

    gap = gain(m[1], p) - gain(m[0], 1 - p)
    return int(gap > (1e-14 if isinstance(gap, float) else 0))


def post(m, k, z):
    values = list(m)
    s = values[k]
    values[k] = 3 * s / (1 + 2 * s) if z else s / (3 - 2 * s)
    return tuple(values)


def bit(v):
    return int(v > (0.5 + 1e-14 if isinstance(v, float) else HALF))


def plan(row, masses, arm, action=None):
    a, b, n, r, x = row
    j = int(b > a)
    m = (F(a, 9), F(b, 9))
    rate = {"cue": HALF, "positive": RATES[2], "count": F(r + 1, n + 2)}.get(
        arm, predict_rate(n, r, masses)
    )
    if arm not in ARMS:
        raise ValueError("Unknown policy")
    p = read(rate, j, x, m)[0] if arm == "key" else gate(rate, j, x)
    k = choose(p, m)
    if action is None:
        return k
    if action != k:
        raise ValueError("Unsealed action")

    def score(values):
        return (
            read(rate, j, x, values)[1]
            if arm == "key"
            else (1 - p) * values[0] + p * values[1]
        )

    return p, score(m), tuple(score(post(m, k, z)) for z in (0, 1))


def streams(rows, masses, choices=None):
    result = {}
    for arm in ARMS:
        if choices is None:
            result[arm] = "".join(str(plan(row, masses, arm)) for row in rows)
        else:
            code = []
            for row, k in zip(rows, choices[arm], strict=True):
                _, before, after = plan(row, masses, arm, int(k))
                code.extend(str(bit(v)) for v in (before, *after))
            result[arm] = "".join(code)
    return result


def save(path, payload):
    with path.open("x") as f:
        json.dump(payload, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def load(root, name):
    return json.loads((root / (name + ".json")).read_text())


if __name__ == "__main__":
    root = Path(sys.argv[1])
    data = list(design())
    weights = fit()
    if sys.argv[2] == "choices":
        root.mkdir(exist_ok=False)
        save(root / "choices.json", streams(data, weights))
    elif sys.argv[2] == "predictions":
        save(root / "predictions.json", streams(data, weights, load(root, "choices")))
    else:
        raise ValueError("Unknown phase")
