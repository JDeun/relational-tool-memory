import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_record_match as f
import torch


class RecordMatch(unittest.TestCase):
    def test_odd_and_zero(self):
        rng = np.random.default_rng(5)
        x = tuple(torch.from_numpy(rng.normal(size=(2, 16))) for _ in range(5))
        y = tuple(v.clone() for v in x)
        y[0][:, 4:7] += 1
        y[1][:, 2] -= 1
        beta = [torch.ones(d, dtype=torch.float64) for d in f.WIDTHS]
        a = f.match(f.difference(x, y), beta)
        b = f.match(f.difference(y, x), beta)
        self.assertTrue(torch.equal(a + b, torch.ones_like(a)))
        self.assertTrue((f.match(f.difference(x, x), beta) == 0.5).all())
        y[0][1, 8] += 1
        with self.assertRaises(ValueError):
            f.difference(x, y)

    def test_two_writes(self):
        steps = np.array([[0, 1, 2, 3, 4, 5, 6], [0, 1, 2, 3, 4, 5, 8]])
        idx = np.zeros((2, 2, 2, 9), int)
        idx[1, :, 1] = 1
        w = f.occurrences(idx, steps)
        self.assertAlmostEqual(w[1].sum(), 0.5)
        self.assertAlmostEqual(w[0].sum(), 1.5)
        idx[1, 0, 0, 0] = 1
        with self.assertRaises(AssertionError):
            f.occurrences(idx, steps)

    def test_exclusion_symmetry_and_ties(self):
        idx = np.zeros((2, 2, 2, 9), int)
        w = np.full(idx.shape, 1 / 36)
        one = tuple(torch.ones(5, 3, 1, d, dtype=torch.float64) for d in f.WIDTHS)
        neg = tuple(-x for x in one)
        a = f.moments(idx, w, one)
        b = f.moments(idx, w, neg)
        beta = f.fit([b, a, a, a], 0)
        ref = f.fit([a, a, a, a], 0)
        for x, y in zip(beta, ref, strict=True):
            np.testing.assert_array_equal(x, y)
        y, err = f.summarize((idx, w, one), beta)
        self.assertLess(err, 1e-12)
        self.assertEqual(y.shape, (2, 7, 3))
        self.assertLess(y[0, 0, 0], 1e-5)
        np.testing.assert_allclose(y[0, -1], [0.25, 0.5, 1])
        zero = f.moments(idx, w, tuple(x * 0 for x in one))
        self.assertTrue(all(not v.any() for v in f.fit([zero] * 4, 1)))
