"""R9042. Signed groups with a shared cause per sector and identical visible twins."""

import numpy as np
from rtm_repair_memodaymigration_sql import _index
from rtm_repair_memodaytwincause_data import diff
from rtm_repair_memodaytwincause_sql import Service

__all__ = ["Service", "graph", "hidden", "probes", "reverse"]


def graph(seed):
    rng = np.random.default_rng(_index(seed, "seed"))
    sector = rng.permutation(np.repeat(np.arange(2, dtype=np.int64), 4))
    sign = 2 * rng.integers(2, size=8, dtype=np.int64) - 1
    return sector, sign


def _graph(sector, sign):
    sector, sign = np.asarray(sector), np.asarray(sign)
    if (
        sector.shape != (8,)
        or sector.dtype.kind not in "iu"
        or not np.array_equal(np.sort(sector), [0] * 4 + [1] * 4)
    ):
        raise ValueError("Expected two sectors with four groups each")
    if (
        sign.shape != (8,)
        or sign.dtype.kind not in "iu"
        or not np.isin(sign, (-1, 1)).all()
    ):
        raise ValueError("Expected eight signs in {-1, 1}")
    return sector, sign.astype(np.int64, copy=False)


def reverse(sector, sign, seed):
    """Change one random relationship per sector without modifying the old graph."""
    sector, sign = _graph(sector, sign)
    rng = np.random.default_rng(_index(seed, "seed"))
    result = sign.copy()
    for k in range(2):
        result[rng.choice(np.flatnonzero(sector == k))] *= -1
    return result


def hidden(n, seed, high, low, sector, sign):
    """A positive orientation assigns the higher flip probability to the monitor."""
    sector, sign = _graph(sector, sign)
    n = _index(n, "sample count")
    if not n or not 0 <= low <= high <= 1:
        raise ValueError("Expected positive n and 0 <= low <= high <= 1")
    rng = np.random.default_rng(_index(seed, "seed"))
    old = rng.integers(2, size=(n, 8, 8), dtype=np.int64)
    latent = 2 * rng.integers(2, size=(n, 2), dtype=np.int64) - 1
    positive = latent[:, sector] * sign > 0
    u = rng.random((n, 8)) < high
    v = rng.random((n, 8)) < low
    b = np.stack([np.where(positive, u, v), np.where(positive, v, u)]).astype(np.int64)
    noise = rng.random((n, 8)) < 0.10
    return {"old": old, "s": b[::-1].copy(), "b": b, "noise": noise}


def probes(old, report, seed):
    """Sample two distinct groups per pair, breaking ties with uniform ranks."""
    d = diff(old, report)
    if d.dtype.kind not in "biu" or not np.isin(d, (0, 1)).all():
        raise ValueError("Expected binary conflicts")
    rng = np.random.default_rng(_index(seed, "seed"))
    ranks = rng.permuted(np.tile(np.arange(8), (len(d), 1)), axis=1)
    return np.sort(np.argsort(ranks + 8 * (d == 0), axis=1)[:, :2], axis=1)
