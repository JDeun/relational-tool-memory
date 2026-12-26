import unittest

import numpy as np
import rtm_repair_memophase_policy as p


class TestPhase(unittest.TestCase):
    def test_kernel(self):
        for rate in (0.30, 0.35, 0.4):
            prob = p.intervals(rate)
            np.testing.assert_allclose(prob[2, 0], prob[2, 1])
            np.testing.assert_allclose(prob.sum(-1), 1)
            self.assertGreater(np.abs(prob[3, 0] - prob[3, 1]).max(), 0.001)
        with self.assertRaises(ValueError):
            p.laws(0.25)

    def test_budget(self):
        np.testing.assert_array_equal(p.schedule()[::2].sum(0), [16, 16, 16, 32, 0, 16])

    def test_unseen(self):
        a = p.schedule()
        start = np.arange(4)
        x = np.tile(start[:, None], (1, 64))
        u = p.path(start, x, 0.35, a)
        for m in range(5):
            y = x.copy()
            y[:, ~a[:, m]] ^= 3
            v = p.path(start, y, 0.35, a)
            for left, right in zip(u, v, strict=True):
                np.testing.assert_array_equal(left[..., m], right[..., m])

    def test_timing(self):
        world = np.zeros((1, 64), int)
        world[:, 2:] = 1
        _, r, v = p.path(np.zeros(1, int), world, 0.4, p.schedule())
        self.assertTrue(r[0, 3, 0])
        self.assertFalse(r[0, 3, 2])
        np.testing.assert_allclose(v[..., 4], 0.5)
