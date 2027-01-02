"""Two different questions: whether to act, and when the next group is redundant."""

import json
from fractions import Fraction as Q

import numpy as np

SEEDS = range(117301001, 117301009)


def gain(p, t, a, m):
    T = sum(x * y for x, y in zip(p, t, strict=True))
    A = sum(x * y * z for x, y, z in zip(p, t, a, strict=True))
    B = sum(x * y * z * w for x, y, z, w in zip(p, t, a, m, strict=True))
    rows = list(zip(p, t, a, m, strict=True))
    value = Q(0)
    for outcome in (0, -1, 1):
        mass = [
            sum(
                x * ((1 - z) if outcome == 0 else z * (1 + w * outcome) / 2)
                for x, y, z, w in rows
                if y == sign
            )
            for sign in (-1, 1)
        ]
        value += max(mass)
    simple = (abs(T - A) + max(abs(A), abs(B)) - abs(T)) / 2
    assert value - (1 + abs(T)) / 2 == simple >= 0
    return simple


def cases():
    p = [Q(1, 4)] * 4
    t = [1, 1, -1, -1]
    return list(
        map(
            str,
            (
                gain(p, t, [Q(1)] * 4, [1, -1, 1, -1]),
                gain(p, t, [Q(1, 2)] * 4, t),
                gain(p, t, [Q(1), Q(1), Q(0), Q(0)], [0] * 4),
            ),
        )
    )


def trial(seed):
    rng = np.random.default_rng(seed)
    counts = np.zeros(7, int)
    for _ in range(128):
        r = rng.integers(1, 18, 4)
        p = [Q(int(x), int(sum(r))) for x in r]
        t = rng.choice([-1, 1], 4).tolist()
        a = [Q(int(x), 16) for x in rng.integers(0, 17, 4)]
        m = [Q(int(x), 8) for x in rng.integers(-8, 9, 4)]
        value = gain(p, t, a, m)
        w = rng.normal(size=(2, 4, 6))
        bound = 2 * np.linalg.norm(w, axis=1)
        u = rng.normal(size=(2, 4))
        u /= np.sqrt(1.0e-6 + np.mean(u * u, axis=1, keepdims=True))
        add = np.einsum("id,idj->ij", u, w)
        x = 9 * rng.normal(size=6)
        signs = np.sign(x + add.sum(0))
        allsafe = (abs(x) > bound.sum(0) + 1.0e-10).all()
        if allsafe:
            assert (np.sign(x) == signs).all()
        safe = []
        for j in range(2):
            y = x + add[j]
            test = (abs(y) > bound[1 - j] + 1.0e-10).all()
            if test:
                assert (np.sign(y) == signs).all()
            safe.append(test)
        counts += [
            int(value > 0),
            int(allsafe),
            *map(int, safe),
            int(any(safe)),
            int(safe[0] != safe[1]),
            int((np.sign(x) != signs).any()),
        ]
    return counts.tolist()


def study(seeds=SEEDS):
    return {"cases": cases(), "rows": [trial(s) for s in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
