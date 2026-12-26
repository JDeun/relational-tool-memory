"""Compare explicit state updates and a low-rank difference without model data."""

import json
import unittest

import numpy as np


def compute(seed, dtype):
    rng = np.random.default_rng(seed)

    def normal(*shape):
        return rng.standard_normal(shape).astype(dtype)

    def unit(z):
        return z / np.sqrt((z * z).sum(axis=-1, keepdims=True) + dtype(1e-6))

    def outer(u, v):
        return u[:, :, None] * v[:, None, :]

    def read(z, s):
        return np.einsum("bd,bdf->bf", z, s)

    def probs():
        return rng.uniform(0.1, 1, size=(8, 1)).astype(dtype)

    u, v = normal(8, 8), normal(8, 6)
    states = [normal(8, 8, 6)]
    states.append(states[0] + outer(u, v))
    projection = normal(6, 8)
    worst = 0.0
    for _ in range(7):
        d = probs()
        u *= d
        for s in states:
            s *= d[:, :, None]
        for _ in range(3):
            k = unit(normal(8, 8))
            beta = probs()
            value = normal(8, 6)
            for s in states:
                s += outer(k, beta * (value - read(k, s)))
            u -= k * (beta * (k * u).sum(axis=1, keepdims=True))
        q = unit(normal(8, 8))
        exact = read(q, states[1]) - read(q, states[0])
        cheap = (q * u).sum(axis=1, keepdims=True) * v
        worst = max(
            worst,
            float(np.max(np.abs(exact - cheap))),
            float(np.max(np.abs(states[1] - states[0] - outer(u, v)))),
        )
    q0, q1 = [unit(q + read(q, s) @ projection) for s in states]
    changed = read(q1, states[1]) - read(q0, states[0])
    fixed = (q0 * u).sum(axis=1, keepdims=True) * v
    # Adding the query contribution makes the decomposition exact again.
    recovered = fixed + read(q1 - q0, states[1])
    worst = max(worst, float(np.max(np.abs(recovered - changed))))
    return worst, np.abs(changed - fixed).max(axis=1)


def audit():
    result = {}
    for dtype, limit in ((np.float64, 1e-12), (np.float32, 1e-5)):
        values = [compute(i, dtype) for i in range(990401, 990417)]
        mismatch = np.concatenate([v for _, v in values])
        result[dtype.__name__] = {
            "maxError": max(v for v, _ in values),
            "limit": limit,
            "changedQueryMisses": int((mismatch > limit).sum()),
            "rows": len(mismatch),
        }
    return result


class Difference(unittest.TestCase):
    def test_domain(self):
        result = audit()
        for entry in result.values():
            self.assertLessEqual(entry["maxError"], entry["limit"])
        self.assertGreater(result["float64"]["changedQueryMisses"], 0)


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, indent=2, allow_nan=False))
