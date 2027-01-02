"""Toy comparisons of vector writes and scalar head projections."""

import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_projected import decisions, diff, read, verify


@unittest.skipIf(torch is None, "requires torch")
class Projected(unittest.TestCase):
    def test_equivalence(self):
        rng = np.random.default_rng(394)
        for n in (8, 16, 32):
            x = rng.normal(size=(n, 2, 16)).astype(np.float32)
            theta = rng.normal(size=17).astype(np.float32)
            z = rng.normal(size=n)
            z[:3] = [0.25, -0.25, 0.249]
            d, e = read(x, theta, z, torch.float64)
            for value in (d, e):
                self.assertLess(verify(x, theta, z, value), 2e-11)
            self.assertEqual(diff(d, e)["threshold"], [0] * 3)
            d, e = read(x, theta, z, torch.float32)
            np.testing.assert_allclose(d, e, rtol=3e-5, atol=3e-5)

    def test_boundaries(self):
        toy = np.tile(np.array([0.25, -0.25]), (3, 4, 1))
        toy[1] = 0.0
        widths = np.full((1, 8), 31)
        reference = np.zeros((2, 4, 2))
        stop, pred, work = decisions(toy, reference, widths)
        self.assertTrue(stop[0].all())
        self.assertFalse(stop[1].any())
        self.assertFalse(pred[:, 1].any())
        self.assertEqual(work[:, 0].tolist(), [43 * 8 * 31, 52 * 8 * 31, 43 * 8 * 31])
        with self.assertRaises(ValueError):
            decisions(toy, reference, widths * 0)

    def test_rounding_signal(self):
        zero = np.zeros((3, 4, 2))
        near = zero.copy()
        near[0, 0, 0] = 1e-13
        near[1, 0, 1] = -0.25
        self.assertEqual(diff(zero, near)["sign"], [1, 0, 0])
        self.assertEqual(diff(zero, near)["threshold"], [0, 1, 0])
        with self.assertRaises(ValueError):
            diff(zero, near[0])
