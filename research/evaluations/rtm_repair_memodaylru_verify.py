"""R8640. Count distinct intervening keys independently; enumerate small traces."""

from itertools import permutations

import numpy as np
import rtm_repair_memodaylru_data as data
from rtm_repair_memodaymirror_text import bank


def distances(keys, n):
    """Distinct keys since last access, n for cold arrivals."""
    x = np.asarray(keys)
    if x.ndim != 2 or x.dtype.kind not in "iu" or x.min() < 0 or x.max() >= n:
        raise ValueError("Invalid key population")
    last = np.full((len(x), n), -1, dtype=np.int32)
    rows = np.arange(len(x))
    out = np.empty_like(x, dtype=np.int32)
    for i, col in enumerate(x.T):
        prev = last[rows, col]
        out[:, i] = np.where(prev == -1, n, (last > prev[:, None]).sum(1))
        last[rows, col] = i
    return out


def count(dist, n, capacity):
    # Cold arrivals remain misses even with capacity greater than the population.
    return np.count_nonzero(dist >= min(capacity, n), axis=1)


def exact(n, r):
    all_rows = np.asarray(sorted(set(permutations(tuple(range(n)) * r))))
    z = distances(all_rows, n)
    hist = np.bincount(z.ravel(), minlength=n + 1)
    np.testing.assert_array_equal(hist, np.array([r - 1] * n + [n]) * len(z))
    return len(z)


def report():
    s = data.read(8639)
    idx = {t: i for i, t in enumerate(bank())}
    arrivals = [idx[t] for t in data.prior.read(8633)["prompts"]]
    rng = np.random.default_rng(863901)
    seq = np.array(
        [
            arrivals,
            [4 * t + a for a in range(4) for t in range(64)],
            *(rng.permutation(256) for _ in range(4096)),
        ]
    )
    pair = seq // 4
    single = 2 * pair + np.isin(seq % 4, [1, 2])
    dual = distances(pair, 64)
    one = distances(single, 128)
    for j, c in enumerate(data.CAPS):
        actual = np.stack(
            [count(dual, 64, c), count(one, 128, 2 * c), count(one, 128, c)], axis=1
        )
        np.testing.assert_array_equal(s["count"][:, :, j], actual)
        mean = np.array([256 - 3 * c, 256 - 2 * c, 256 - c])
        np.testing.assert_array_equal(s["expected"][:, j], mean)
    np.testing.assert_array_equal(s["full"], np.full(len(seq), 64))
    np.testing.assert_array_equal(s["count"][2:].sum(0), 4096 * s["mean"])
    np.testing.assert_allclose(
        s["bounds"], np.percentile(s["count"][2:], [2.5, 97.5], axis=0)
    )
    totals = s["count"][2:, :2, data.CAPS.index(16)].sum(0)
    np.testing.assert_allclose(s["saved"], (totals[1] - totals[0]) / totals[1])
    np.testing.assert_equal(bool(s["passes"]), bool(totals[0] * 10 <= totals[1] * 9))
    error = np.max(np.abs(s["expected"] - s["mean"]))
    trials = np.array([exact(*pair) for pair in ((2, 4), (3, 3), (4, 2))])
    return {
        "run": 8640,
        "registration": data.REG,
        "sources": [data.PINS[8633], data.PINS[8639]],
        "layout": "Distinct reuse distances, exact integer histograms for (n,r)=(2,4),(3,3),(4,2).",
    }, {
        "maxError": np.asarray(error),
        "checked": trials,
        "consistent": np.asarray(error < 1),
    }


if __name__ == "__main__":
    data.io.save(data.file(8640, "verify"), *report())
