"""The utility teacher depends only on which endpoint is closer, weighted by cost."""

import unittest

import numpy as np
import rtm_record_utility as study
import torch


class UtilityChecks(unittest.TestCase):
    def test_binary_endpoint(self):
        rng = np.random.default_rng(1032)
        u, v = rng.uniform(size=(2, 256))
        y = rng.integers(2, size=len(u))
        g = study.benefit(u, v, y)
        np.testing.assert_allclose(g, (y - v) ** 2 - (y - u) ** 2, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(g > 0, (u > v) == y.astype(bool))
        np.testing.assert_array_equal(study.benefit(v, v, y), 0.0)
        np.testing.assert_allclose(study.benefit(1 - u, 1 - v, 1 - y), g, atol=1e-14)

    def test_information_controls(self):
        x = torch.arange(9, dtype=torch.float64).reshape(1, -1)
        blind = study.select(x, "blind")
        torch.testing.assert_close(blind[:, 6:], x[:, 6:])
        self.assertEqual(int(blind[:, :6].count_nonzero()), 0)
        self.assertEqual(int(study.select(x, "constant")[:, 1:].count_nonzero()), 0)
        self.assertEqual(int(x.count_nonzero()), 8)
