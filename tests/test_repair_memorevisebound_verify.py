"""Synthetic grid, no-swap identity, and replay checks for R7872."""

import unittest

import numpy as np
import rtm_repair_memorevisebound_verify as verifier

RATES = ((0.25, 0.10), (0.10, 0.25), (0.45, 0.05), (0.05, 0.45), (0.20, 0.20))


def _law(p):
    coeff = np.array([1.0])
    for _ in range(12):
        coeff = np.convolve(coeff, [1 - p, p])
    return coeff


def _policy():
    grid = np.arange(101) / 200
    laws = np.stack([_law(p) for p in grid])
    gap = grid[:, None] - grid[None, :]
    upper = []
    lower = []
    for t in range(1, 14):
        prob = laws @ np.triu(np.ones((13, 13)), t) @ laws.T
        upper.append(np.tril((gap[:-1, :-1] + 0.005) * prob[:-1, 1:]).max())
        lower.append(np.tril(gap * prob).max())
    t = next(i for i, u in enumerate(upper, 1) if u <= 0.01)
    reverse = []
    for a, b in RATES:
        joint = np.outer(_law(a), _law(b))
        naive = np.triu(joint, 1).sum() + np.trace(joint) / 2
        reverse.append(
            [
                np.triu(joint, t).sum(),
                0.0,
                naive,
                np.triu(joint, t - 1).sum(),
                np.triu(joint, t + 1).sum(),
                float(a < b) + 0.5 * (a == b),
            ]
        )
    return {
        "upper": np.array(upper),
        "lower": np.array(lower),
        "threshold": np.array(t),
        "reverse": np.array(reverse),
    }


def _example():
    v = np.random.default_rng(7872).integers(-1, 2, (2, 64, 2, 2, 2, 15), dtype=np.int8)
    v[..., 0] = 1 - 2 * np.arange(2)
    v[..., 1] = 1 - 2 * np.arange(2)[:, None]
    v[..., 2] = 0
    x = _policy()
    clean = (
        0.5 + (v[:, :, :, 0, 0] - v[:, :, :, 1, 1]).reshape(2, 16, 8, 15).mean(2) / 4
    )
    wrong = (
        0.5 + (v[:, :, :, 1, 0] - v[:, :, :, 0, 1]).reshape(2, 16, 8, 15).mean(2) / 4
    )
    groups = np.empty((2, 16, 5, 15, 6))
    for i, (a, b) in enumerate(RATES):
        normal = (1 - a - b) * clean + (a - b) * wrong + b
        swapped = (1 - a - b) * clean + (b - a) * wrong + a
        groups[:, :, i] = (
            normal[..., None] + (swapped - normal)[..., None] * x["reverse"][i]
        )
    return (
        {"vote": v},
        x,
        {
            "groups": groups,
            "summary": groups.mean((1, 2)),
            "clean": clean,
            "wrong": wrong,
        },
    )


class TestReviseBound(unittest.TestCase):
    def test_integer_grid(self):
        x = verifier._policy()
        self.assertEqual(x["threshold"], 3)
        self.assertGreater(x["lower"][1], 0.01)
        self.assertLess(x["upper"][2], 0.01)
        self.assertTrue(np.all(x["lower"] <= x["upper"]))
        self.assertTrue(np.all(np.diff(x["upper"]) < 0))
        self.assertEqual(x["upper"][-1], 0)
        all_correct = verifier._audit(0, 200)
        half_errors = verifier._audit(100, 200)
        counts = verifier._tails(all_correct, half_errors)
        self.assertEqual(counts[0], 200**24)
        self.assertEqual(counts[12], 200**24 // 4096)
        self.assertEqual(counts[13], 0)

    def test_arbitrary_readers(self):
        z, x, y = _example()
        result = verifier.verify(z, x, y)
        groups = result["groups"]
        np.testing.assert_allclose(groups[0, 0, 0, :3, 1], [0.9, 0.75, 0.5])
        np.testing.assert_allclose(groups[1, 1, 1, :3, 5], [0.9, 0.75, 0.5])
        np.testing.assert_allclose(groups[:, :, :, 2], 0.5)
        self.assertLess(
            np.max(groups[:, :, [0, 2, 4], :, 1] - groups[:, :, [0, 2, 4], :, 0]), 0.01
        )
        np.testing.assert_allclose(result["wrong"][1, 0, :3], [1, 0, 0.5])

    def test_corruption(self):
        z, x, y = _example()
        x["threshold"] += 1
        with self.assertRaisesRegex(AssertionError, "threshold"):
            verifier.verify(z, x, y)
        x["threshold"] -= 1
        y["wrong"][0, 2, 3] += 0.01
        with self.assertRaisesRegex(AssertionError, "wrong"):
            verifier.verify(z, x, y)
