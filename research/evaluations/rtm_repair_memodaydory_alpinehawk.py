"""Exact pooled priors across four held-out outcomes and a binary audit."""

import json

import numpy as np
import rtm_repair_memodaydory_sprucelark as s
import rtm_repair_memodaydory_tealfinch as c


def pooled(fields):
    n, t, scan, tests, base, obs = fields
    linear = int((base[0] ^ base[1:]) @ (1 << np.arange(n)))

    def offset(x):
        return int(base[0]) ^ ((int(x) & linear).bit_count() % 2)

    keys = c.atoms(n)
    code = c.encode(keys, scan.tolist())
    query = c.labels(keys, list(map(int, t)))
    x, y, z = map(offset, t)
    label = 2 * (x ^ y) + (x ^ z)
    pattern = sum(
        (int(a) ^ offset(k)) << i
        for i, (k, a) in enumerate(zip(scan, obs, strict=True))
    )
    hist = np.zeros((3, 3, 6, 8))
    peak = 0
    for j, h in enumerate(c.FACTORS):
        w = c.weights(keys, n, h)
        total = sum(w.values())
        for l, a in enumerate(tests):
            bins = c.group(keys, code, query, int(a), w)
            peak = max(peak, len(bins[0]))
            first, second = c.contract(bins, pattern)
            one = np.array(first, float) / total
            two = np.array(second, float) / (total**2 - bins[1])
            adjust = np.arange(8) ^ (label + 4 * offset(a))
            for i, r in enumerate((0.2, 0.5, 0.8)):
                hist[i, j, l] = ((1 - r) * one + r * two)[adjust]
    return hist.reshape(9, 6, 2, 4), peak


def case(rng, n):
    fields, _ = s.scene(rng, (n, 0.55, 0.7))
    p, peak = pooled(fields)
    q, _, (count, _, _) = s.analyze(fields)
    error = float(np.abs(p - q).max())
    assert error < 1.0e-11
    mismatch = [0, 0]
    for a, b in zip(p, q, strict=True):
        u, v = [t / t[0].sum() for t in (a, b)]
        mismatch[0] += int(not np.array_equal(s.h.plan(u), s.h.plan(v)))
        mismatch[1] += int(
            any(
                not np.array_equal(x, y)
                for x, y in zip(s.h.decisions(u), s.h.decisions(v), strict=True)
            )
        )
    return [n, len(c.atoms(n)), count, peak, error, *mismatch]


def study(first):
    def trial(rng):
        return [case(rng, n) for n in range(5, 10) for _ in range(8)]

    return [trial(np.random.default_rng(seed)) for seed in range(first, first + 8)]


if __name__ == "__main__":
    print(
        json.dumps(
            [study(i) for i in (57801001, 57901001)], sort_keys=True, allow_nan=False
        )
    )
