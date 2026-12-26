"""Check the budget against all binary targets and against future edits."""

import unittest
from itertools import product

import numpy as np
import rtm_trust_receipt_budget as b


class TestReceiptBudget(unittest.TestCase):
    def test_release(self):
        cost = np.array([[0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0]])
        step = np.array([0, 1])
        np.testing.assert_allclose(
            b.scale(cost, step, 0.6, True), [[1, 1, 0.45, 0.15], [1, 0.2, 0.2, 0.2]]
        )
        np.testing.assert_allclose(
            b.scale(cost, step, 0.6, False),
            [[1, 1, 0.6, 0], [1, 0.6, 0, 0]],
            atol=1e-14,
        )

    def test_every_target(self):
        rng = np.random.default_rng(1511)
        p = rng.random((8, 7))
        pair = rng.random((8, 2, 7))
        step = rng.integers(0, 7, 8)
        pair = np.where(np.arange(7) >= step[:, None, None], pair, p[:, None])
        for paced, cap in product((True, False), b.BUDGETS):
            out = b.limit(p, pair, step, cap, paced)
            other = b.limit(p, pair[:, ::-1], step, cap, paced)
            np.testing.assert_array_equal(out, other[:, ::-1])
            for bits in product((0, 1), repeat=7):
                diff = np.abs(np.diff((out - np.array(bits)) ** 2, axis=1)).sum(-1)
                self.assertLessEqual(diff.max(), cap + 1e-12)
            changed = pair.copy()
            changed[:, :, 4:] = p[:, None, 4:]
            np.testing.assert_array_equal(
                out[:, :, :4], b.limit(p, changed, step, cap, paced)[:, :, :4]
            )

    def test_correction(self):
        p = np.full((2, 3), 0.5)
        q = np.stack((p - 0.2, p + 0.2), axis=1)
        out = b.limit(p, q, np.array([0, 0]), 0.512, True)
        bit = np.array([1, 0])
        expected = b.replay(p, out, bit).copy()
        self.assertTrue(np.all(b.replay(p, out, 1 - bit) != expected))
        np.testing.assert_array_equal(b.replay(p, out, np.array([-1, -1])), p)
        np.testing.assert_array_equal(b.replay(p, out, bit), expected)
