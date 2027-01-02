"""Check profile inference against exhaustive latent-provider and coin draws."""

import unittest
from itertools import product
from math import prod

import numpy as np
from rtm_repair_memomatrix_bayes import adaptive, posterior


def _enumerate(a, h, probe, shared):
    coins = [(0,) * 8, (1,) * 8] if shared else list(product((0, 1), repeat=8))
    tally = np.zeros((4, 6, 4))
    for b, d in product(range(4), repeat=2):
        likelihood = prod(0.75 if hist == old else 1 / 12 for hist, old in zip(h, a[b]))
        transition = 0.5 if b == d else 1 / 6
        weight = likelihood * transition / (4 * len(coins))
        for coin in coins:
            outcome = [
                h[i] if coin[i] and h[i] != a[b, i] else a[d, i] for i in range(8)
            ]
            for index, value in enumerate(outcome[2:]):
                tally[outcome[probe], index, value] += weight
    tally /= tally.sum() / 6
    prob = np.empty((5, 6, 4))
    prob[0] = tally.sum(axis=0)
    receipt = tally.sum((1, 2)) / 6
    for r, p in enumerate(receipt):
        prob[1 + r] = tally[r] / p if p else prob[0]
    return prob, receipt, tally.max(-1).sum() / 6


class MatrixBayesTest(unittest.TestCase):
    def test_two_laws_both_probes(self):
        rng = np.random.default_rng(374)
        a = rng.integers(4, size=(5, 4, 8))
        h = rng.integers(4, size=(5, 8))
        h[0, 1:] = a[0, 3, 1:]
        # One paired example differs solely in the order of probe items.
        swap = [1, 0, 2, 3, 4, 5, 6, 7]
        a[-1], h[-1] = a[1][:, swap], h[1, swap]
        value = np.zeros((5, 2))
        for shared in (False, True):
            for alt in range(2):
                probe = (np.arange(5) + alt) % 2
                prob, receipt = posterior(a, h, probe, shared)
                self.assertEqual(prob.shape, (5, 5, 6, 4))
                self.assertEqual(receipt.shape, (5, 4))
                self.assertEqual(prob.dtype, np.float64)
                self.assertEqual(receipt.dtype, np.float64)
                for i, index in enumerate(probe):
                    p, r, accuracy = _enumerate(a[i], h[i], index, shared)
                    np.testing.assert_allclose(prob[i], p, atol=1e-12, rtol=0)
                    np.testing.assert_allclose(receipt[i], r, atol=1e-12, rtol=0)
                    if not shared:
                        value[i, index] = accuracy
        self.assertEqual(set(value.argmax(1)), {0, 1})
        np.testing.assert_array_equal(adaptive(a, h), value.argmax(1))

    def test_global_coin_and_unreachable_replies(self):
        a = np.zeros((2, 4, 8), dtype=np.uint8)
        h = np.ones((2, 8), dtype=np.int32)
        probe = np.array([0, 1])
        p, receipt = posterior(a, h, probe, shared=True)
        independent, other = posterior(a, h, probe, shared=False)
        np.testing.assert_array_equal(receipt, [[0.5, 0.5, 0, 0]] * 2)
        np.testing.assert_array_equal(other, receipt)
        np.testing.assert_array_equal(p[:, 1, :, 0], 1)
        np.testing.assert_array_equal(p[:, 2, :, 1], 1)
        np.testing.assert_array_equal(p[:, 3], p[:, 0])
        np.testing.assert_array_equal(p[:, 4], p[:, 0])
        np.testing.assert_array_equal(independent[..., :2], 0.5)
        np.testing.assert_array_equal(independent[..., 2:], 0)
        np.testing.assert_array_equal(adaptive(a, h), [0, 0])

    def test_no_historical_exceptions(self):
        a = np.zeros((1, 4, 8), dtype=int)
        h = np.zeros((1, 8), dtype=int)
        for law in (False, True):
            p, r = posterior(a, h, [0], law)
            np.testing.assert_array_equal(r, [[1, 0, 0, 0]])
            np.testing.assert_array_equal(p[..., 0], 1)
            np.testing.assert_array_equal(p[..., 1:], 0)

    def test_invalid_input(self):
        a = np.zeros((1, 4, 8), dtype=int)
        h = np.zeros((1, 8), dtype=int)
        for bad in (
            (a, h, [2], True),
            (a, h, [0.5], False),
            (a, h, [0, 1], False),
            (a[:, :3], h, [1], True),
            (a, h[:, :7], [1], True),
            (a + 4, h, [1], False),
            (a, h - 1, [0], False),
        ):
            with self.assertRaises(ValueError):
                posterior(*bad)
        with self.assertRaises(TypeError):
            posterior(a, h, [0], "shared")


if __name__ == "__main__":
    unittest.main()
