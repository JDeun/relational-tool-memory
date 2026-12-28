"""Test exact grouped response contractions against the expanded numerators."""

import json
from fractions import Fraction

import numpy as np

SEEDS = range(120101001, 120101009)


def cross(v, lt):
    return np.einsum("nkj,nkjd->njd", v, lt)


def read(w, table):
    return np.einsum("nj,njd->nd", w, table)


def trial(seed):
    rng = np.random.default_rng(seed)
    n = 128
    v = rng.integers(1, 10, (n, 6, 16))
    w = rng.integers(1, 8, (n, 16))
    t = rng.choice([-1, 1], (n, 6, 16, 2))
    cuts = np.sort(rng.integers(0, 25, (n, 6, 16, 2, 2)), axis=-1)
    z = np.diff(cuts, prepend=0, append=24, axis=-1)
    lt = (z[..., None] * t[..., None, None, :]).reshape(n, 6, 16, 12)
    table = cross(v, lt)
    got = read(w, table)
    ref = np.einsum("nkj,nkjd->nd", v * w[:, None, :], lt)
    assert np.array_equal(ref, got)
    den = 24 * (v * w[:, None, :]).sum((1, 2))

    def act(x):
        return abs(x.reshape(n, 2, 6)).sum(2).argmax(1)

    for i in range(n):
        for x, y in zip(got[i], ref[i], strict=True):
            assert Fraction(int(x), int(den[i])) == Fraction(int(y), int(den[i]))
    means = cross(v, t) / v.sum(1)[..., None]
    wrong = read(
        w,
        (cross(v, z.reshape(n, 6, 16, 6))[..., None] * means[:, :, None, :]).reshape(
            n, 16, 12
        ),
    )
    stale = read(w, cross(np.roll(v, 1, axis=1), lt))
    assert np.array_equal(
        read(w + 1, table), np.einsum("nkj,nkjd->nd", v * (w + 1)[:, None], lt)
    )

    def compare(y):
        return [
            int((abs(y - ref).max(1) > 1.0e-8).sum()),
            int((act(y) != act(ref)).sum()),
            int(((y >= 0) != (ref >= 0)).any(1).sum()),
        ]

    return [n, *compare(wrong), *compare(stale)]


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
