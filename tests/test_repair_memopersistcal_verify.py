"""Synthetic confirmation replay with explicit truth and error enumeration."""

import unittest
from functools import lru_cache
from math import comb

import numpy as np
import rtm_repair_memopersistcal_verify as verifier

RATES = np.array([[0.25, 0.1], [0.1, 0.25], [0.45, 0.05], [0.05, 0.45], [0.2, 0.2]])


def _profiles(v):
    out = np.zeros((2, 3, 64, 5, 9))
    for i, (a, b) in enumerate(RATES):
        for j, t, e, f in np.ndindex(2, 2, 2, 2):
            weight = 0.25 * (a if e else 1 - a) * (b if f else 1 - b)
            vote = v[:, :, :, j, t ^ e, t ^ f]
            out[:, :, :, i] += weight * ((vote == 1 - 2 * t) + 0.5 * (vote == 0))
    return out.reshape(2, 3, 16, 4, 5, 9).mean(3).transpose(0, 2, 3, 4, 1)


def _law(p):
    return [comb(12, k) * p**k * (1 - p) ** (12 - k) for k in range(13)]


@lru_cache(maxsize=1)
def _example():
    rng = np.random.default_rng(7941)
    shape = (2, 3, 64, 2, 2, 2, 9)
    dev = rng.integers(-1, 2, shape, dtype=np.int8)
    test = rng.integers(-1, 2, shape, dtype=np.int8)
    # Reader zero prefers the second or first observation depending on
    # the selected extreme profile. Reader one is tied across all three.
    dev[:, 0, ..., 0] = 1 - 2 * np.arange(2)
    dev[:, 1, ..., 0] = 0
    dev[:, 2, ..., 0] = 1 - 2 * np.arange(2)[:, None]
    dev[..., 1] = 0
    dev[:, :2, ..., 2] = 1 - 2 * np.arange(2)
    dev[:, 2, ..., 2] = 0
    accuracy = _profiles(dev).mean(1)
    scores = _profiles(test)
    laws = np.stack([np.outer(_law(a), _law(b)) for a, b in RATES])
    choice = np.zeros((2, 13, 13, 9, 3))
    mix = np.zeros((2, 5, 9, 3))
    groups = np.zeros((2, 16, 5, 11))
    for i, j in np.ndindex(13, 13):
        mass = laws[:, i, j]
        prob = mass / mass.sum()
        expected = (accuracy * prob[:, None, None]).sum(1)
        winners = expected >= expected.max(-1, keepdims=True) - 1e-12
        winners[winners[:, :, 1]] = [False, True, False]
        weights = winners / winners.sum(-1, keepdims=True)
        choice[:, i, j] = weights
        mix += mass[:, None, None] * weights[:, None]
        groups[..., :9] += mass[:, None] * (scores * weights[:, None, None]).sum(-1)
        baseline = 0 if i - j >= 2 else 2 if j - i >= 2 else 1
        groups[..., 9] += mass * scores[..., 0, baseline]
    groups[..., 10] = scores[..., 0, 1]
    x = {"accuracy": accuracy, "choice": choice, "mix": mix, "rates": RATES}
    y = {
        "groups": groups,
        "summary": groups.mean((1, 2)),
        "guard": groups[..., 0].mean(1) - groups[..., 9].mean(1),
    }
    return {"vote": dev}, {"vote": test}, x, y


class TestPersistCal(unittest.TestCase):
    def test_replay(self):
        dev, z, x, y = _example()
        out = verifier.verify(dev, z, x, y)
        for k in y:
            np.testing.assert_allclose(out[k], y[k], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(x["choice"][0, 12, 0, 0], [1, 0, 0])
        np.testing.assert_array_equal(x["choice"][1, 0, 12, 0], [0, 0, 1])
        np.testing.assert_array_equal(x["choice"][0, 12, 12, 0], [0.5, 0, 0.5])
        np.testing.assert_array_equal(x["choice"][..., 1:3, 1], 1)
        np.testing.assert_allclose(x["accuracy"][0, :, 0, 0], 1 - RATES[:, 1])

    def test_normalized_tie_boundary(self):
        denominator = 10**30
        best = denominator // 2
        eps = 10**18
        self.assertEqual(
            verifier._winner([best, best - eps, 0], denominator), (0, 2, 0)
        )
        self.assertEqual(
            verifier._winner([best, best - eps - 1, 0], denominator), (2, 0, 0)
        )
        self.assertEqual(
            verifier._winner([best, 0, best - eps], denominator), (1, 0, 1)
        )

    def test_independent_panels_and_corruption(self):
        dev, z, x, y = _example()
        with self.assertRaisesRegex(AssertionError, "accuracy"):
            verifier.verify(z, z, x, y)
        with self.assertRaisesRegex(AssertionError, "groups"):
            verifier.verify(dev, dev, x, y)
        for k in ("choice", "mix"):
            broken = x[k].copy()
            broken.flat[-1] += 0.125
            with self.subTest(key=k), self.assertRaisesRegex(AssertionError, k):
                verifier.verify(dev, z, {**x, k: broken}, y)
        with self.assertRaisesRegex(AssertionError, "guard"):
            verifier.verify(dev, z, x, {**y, "guard": -y["guard"]})
