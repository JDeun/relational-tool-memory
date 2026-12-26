import unittest

import numpy as np
import torch

from research.runtime.rtm_factored_trust import MODES, FactoredTrust, solve, terms
from research.runtime.rtm_two_gain import TwoGain, moments


class TestFactored(unittest.TestCase):
    def test_nested(self):
        rng = torch.Generator().manual_seed(5347)
        p, order, w = torch.rand((3, 3, 432), generator=rng, dtype=torch.float64)
        k = torch.arange(432) % 288
        fixed = p[0].clone()
        u, v = p[0] - p[1], p[2] - p[1]
        y = p[1]
        stats = terms(k, p, fixed, u, v, order, y, w)
        solutions = {n: solve(stats.numpy(), n) for n in MODES}
        for table, loss, err in solutions.values():
            self.assertLessEqual(solutions["full"][1], loss + 1e-10)
            self.assertLessEqual(err, 1e-10)
        tied = solutions["tied"][0]
        np.testing.assert_array_equal(tied[:, 1], tied[:, 2])
        old = TwoGain(moments(k, p, fixed, order, y, w))
        restored = FactoredTrust(solutions["previous"][0])
        torch.testing.assert_close(
            old(k, p, fixed, order),
            restored(k, p, fixed, u, v, order),
            atol=1e-12,
            rtol=0,
        )
        self.assertFalse(restored.table[:, 1:3].any())

    def test_boundary(self):
        st = np.zeros((288, 5, 5))
        for n in MODES:
            self.assertFalse(solve(st, n)[0].any())
        st[:] = np.outer([0, 1, 0, 0, 10], [0, 1, 0, 0, 10])
        a = solve(st, "full")[0]
        np.testing.assert_array_equal(a[:, 1], 1.0)
        with self.assertRaises(ValueError):
            solve(-st, "full")
