"""Integer challenge choice and exact equality of histogram numerators."""

import json

import numpy as np
from rtm_repair_memodaydory_alpinehawk import c, pooled, s

SEEDS = range(58201001, 58201009)


def allrows(fields):
    n, t, scan, tests, b, y = fields
    keys = c.atoms(n)
    code = c.encode(keys, scan.tolist())
    query = c.labels(keys, t.tolist())
    linear = int((b[0] ^ b[1:]) @ (1 << np.arange(n)))

    def offset(k):
        return int(b[0]) ^ ((int(k) & linear).bit_count() % 2)

    x, u, v = map(offset, t)
    flip = 2 * (x ^ u) + (x ^ v)
    target = sum(
        (offset(k) ^ int(z)) << l for l, (z, k) in enumerate(zip(y, scan, strict=True))
    )
    rules, labels, replies, _ = s.identify(fields)
    i, j = rules.T
    results = {}
    for h, factor in enumerate(c.FACTORS):
        w = c.weights(keys, n, factor)
        total = sum(w.values())
        assert total**2 < 2**63
        den = total**2 - sum(v * v for v in w.values())
        a = np.zeros(1 << n, dtype=np.int64)
        a[keys] = [w[q] for q in keys]
        mass = np.where(i == 0, a[j], 2 * a[i] * a[j])
        full = np.zeros((2, 6, 8), dtype=np.int64)
        slim = np.zeros_like(full)
        for l, k in enumerate(tests):
            np.add.at(
                full[:, l], ((i > 0).astype(int), 4 * replies[:, l] + labels), mass
            )
            grouped = c.group(keys, code, query, int(k), w)
            slim[:, l] = np.array(c.contract(grouped, target))[
                :, np.arange(8) ^ (flip + 4 * offset(k))
            ]
        assert np.array_equal(full, slim)
        for r, (numerator, divisor) in enumerate(((1, 5), (1, 2), (4, 5))):
            # The middle prior is 1/2; the others are 1/5 and 4/5.
            def combine(
                table, numerator=numerator, divisor=divisor, den=den, total=total
            ):
                one, two = table.astype(object)
                return (
                    (divisor - numerator) * den * one + numerator * total * two
                ).reshape(6, 2, 4)

            z = combine(full)
            assert np.array_equal(z, combine(slim))
            assert len(set(z.sum((1, 2)))) == 1
            results[3 * r + h] = z
    return results


def utility(z):
    p = z @ s.h.BITS
    v = np.maximum(p, z.sum(-1, keepdims=True) - p).sum((1, 2))
    return np.stack([v, z.max(2).sum(1)])


def compare(fields):
    exact = allrows(fields)
    dense = s.analyze(fields)[0]
    sparse = pooled(fields)[0]
    count = np.zeros((2, 2, 2), int)
    for i, z in exact.items():
        u = utility(z)
        plan = u.argmax(1)
        for j, q in enumerate((dense, sparse)):
            choice = s.h.plan(q[i] / q[i, 0].sum())
            for metric, (a, b) in enumerate(zip(plan, choice, strict=True)):
                if a != b:
                    count[j, metric, int(u[metric, a] > u[metric, b])] += 1
    return count


def study(seeds=SEEDS):
    def trial(rng):
        return [
            sum(compare(s.scene(rng, (n, 0.45, 0.55))[0]) for _ in range(4)).tolist()
            for n in range(5, 10)
        ]

    return [trial(np.random.default_rng(i)) for i in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
