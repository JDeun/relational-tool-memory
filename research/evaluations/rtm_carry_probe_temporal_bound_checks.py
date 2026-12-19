"""Test the R1890 outcome interval without any evaluation targets."""

import unittest

import numpy as np
from rtm_carry_probe_temporal_bound import interval


class Envelope(unittest.TestCase):
    def test_interior(self):
        rng = np.random.default_rng(1890)
        m = rng.random((2, 24, 3, 2))
        for free in [(), (0,), (1, 2), (0, 1, 2)]:
            lo, hi = interval(m, free)
            w = np.ones((3, 128))
            for i in free:
                w[i] = np.exp(rng.uniform(-0.8, 0.8, 128))
            p = (m[..., 1] @ w) / (m.sum(-1) @ w)
            self.assertTrue((p >= lo[..., None] - 1e-14).all())
            self.assertTrue((p <= hi[..., None] + 1e-14).all())
            if not free:
                np.testing.assert_allclose(lo, hi)

    def test_zeros(self):
        m = np.array([[[0, 0], [0.2, 0.8], [0, 0]], [[0.05, 0.2], [0.15, 0.6], [0, 0]]])
        for end in interval(m, range(3)):
            np.testing.assert_allclose(end, 0.8)
        with self.assertRaises(AssertionError):
            interval(m * 0, range(3))
