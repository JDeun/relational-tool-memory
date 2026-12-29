"""Two independent sessions distinguish persistent reversal from transient noise."""

import json
from fractions import Fraction as F
from itertools import product

import numpy as np

SEEDS = range(155801001, 155801005)
R = ((0, 0), (0, 0), (1, 1), (1, 1), (2, 2), (2, 2), (0, 2), (2, 0))
KINDS = ("aligned", "reverse", "random", "independent", "stable")
N = 32768


def likelihood(d):
    r = (F(1, 10), F(9, 10))
    return (
        sum((1 - a) * (1 - b) * (d if a != b else 1 - d) / 2 for a in r for b in r)
        * F(15, 32) ** 2
    )


G = tuple(likelihood(d) for d in (F(1, 20), F(1, 2), F(19, 20)))


def average(x):
    return sum(x, F(0)) / len(x)


def simulate_law(rows):
    a = [G[i] + G[j] for i, j in rows]
    b = [G[i] * G[j] for i, j in rows]
    v = average([(G[i] - G[j]) ** 2 for i, j in rows])
    mu, nu = average(a), average(b)
    j = average([(x - mu) ** 2 + (y - nu) ** 2 for x, y in zip(a, b)])
    return v, j, mu, nu


def features(pair, mu, nu):
    x, y = pair
    return (x - y, x + y - mu, x * y - nu)


def exact(rows):
    v, j, mu, nu = simulate_law(rows)

    # Integrate one peer. Averaging seven peers leaves the expectation unchanged.
    def channel(pair):
        p, q = map(G.__getitem__, pair)
        z = []
        for x, y in product((0, 1), repeat=2):
            weight = (p if x else 1 - p) * (q if y else 1 - q)
            z.append([weight * u for u in features((x, y), mu, nu)])
        return tuple(map(sum, zip(*z)))

    tab = {s: channel(s) for s in rows}
    score = {}
    for kind in KINDS[:4]:
        values = []
        for s in rows:
            a, b, c = tab[s]
            states = {
                "aligned": [s],
                "reverse": [s[::-1]],
                "random": [s, s[::-1]],
                "independent": rows,
            }[kind]
            values.append(
                (
                    average([a * tab[t][0] for t in states]),
                    average([b * tab[t][1] + c * tab[t][2] for t in states]),
                )
            )
        d, w = map(average, zip(*values))
        score[kind] = (d, w, d * d)
    score["stable"] = tuple(
        (a + b) / 2 for a, b in zip(score["aligned"], score["reverse"])
    )
    assert list(score.values()) == [
        (v, j, v * v),
        (-v, j, v * v),
        (0, j, 0),
        (0, 0, 0),
        (0, j, v * v),
    ]
    return score


def draw(s, kind, n=N):
    rng = np.random.default_rng(s)
    law = np.array(R)
    _, _, mu, nu = simulate_law(R)
    stable = rng.integers(2, size=n).astype(bool)
    out = []
    for _ in range(2):
        source = law[rng.integers(len(law), size=n)]
        flip = {
            "aligned": False,
            "reverse": True,
            "random": rng.random(n) < 0.5,
            "independent": False,
            "stable": stable,
        }[kind]
        if kind == "independent":
            target = law[rng.integers(len(law), size=n)]
        else:
            target = np.where(
                np.broadcast_to(flip, (n,))[:, None], source[:, ::-1], source
            )
        # Apply new per-device modes, then invert them before taking the signed contrast.
        rates = np.concatenate([np.broadcast_to(source, (7, n, 2)), target[None]])
        mode = rng.random((8, n)) < 0.5
        rates = np.where(mode[..., None], rates[..., ::-1], rates)
        z = (rng.random(rates.shape) < np.array(G, float)[rates]).astype(float)
        d, u, w = features(z.transpose(2, 0, 1), float(mu), float(nu))
        d *= 1 - 2 * mode
        out.append([v[-1] * v[:7].mean(0) for v in (d, u, w)])
    vals = np.stack([out[0][0], out[0][1] + out[0][2], out[0][0] * out[1][0]])
    return [vals.sum(1).tolist(), (vals**2).sum(1).tolist()]


def study(seeds):
    result = {}
    for i, (k, expect) in enumerate(exact(R).items()):
        points = [draw(s + 100 * i, k) for s in seeds]
        n = N * len(points)
        z, v = np.sum(points, axis=0)
        se = np.sqrt((v - z * z / n) / n / (n - 1))
        assert np.all(abs(z / n - np.array(expect, float)) <= 5 * se)
        result[k] = [list(map(str, expect)), points]
    return result


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
