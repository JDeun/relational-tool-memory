import unittest

import numpy as np
import torch

from research.runtime.rtm_group_trust import GroupTrust, indices, solve
from research.runtime.rtm_split_trust import keys


class TestGroup(unittest.TestCase):
    def test_symmetric(self):
        # Each group's optimal scalar is the opposite endpoint.
        best, w, lo, hi = solve(
            np.array([0.0, -1.0]),
            np.ones((2, 1)),
            np.array([[0.0], [1.0]]),
            np.array([0.5]),
            0.3,
        )
        self.assertAlmostEqual(best[0], 0.5)
        self.assertAlmostEqual(w.sum(), 1)
        self.assertAlmostEqual(lo, -0.25)
        self.assertAlmostEqual(hi, -0.25)

    def test_one_group(self):
        args = (
            np.array([0.125]),
            np.array([[1.0, 2.0]]),
            np.array([[0.5, 4.0]]),
            np.array([0.25, 0.5]),
        )
        t, _, lo, hi = solve(*args, 1.0)
        np.testing.assert_allclose(t, [0.375, 1])
        self.assertAlmostEqual(lo, hi)
        with self.assertRaises(ValueError):
            solve(*args, 0)

    def test_ignore_order_for_key(self):
        x = torch.zeros((30, 43), dtype=torch.float64)
        x[:, 2] = 1
        x[:, 4] = torch.arange(30)
        p = x[:, 8] + 0.4
        z = torch.rand(
            (3, 30), dtype=p.dtype, generator=torch.Generator().manual_seed(4)
        )
        idx = indices(x, p)
        torch.testing.assert_close(idx.expand_as(z), keys(x, p, z) // 2)
        m = GroupTrust(np.ones(288), np.zeros(288))
        torch.testing.assert_close(m(x, p, z), z)
        torch.testing.assert_close(m(x, p, z, coarse=True), p.expand_as(z))
