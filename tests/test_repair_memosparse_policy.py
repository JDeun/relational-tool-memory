import unittest

import numpy as np
import rtm_repair_memosparse_policy as p


class TestFrequency(unittest.TestCase):
    def test_budget(self):
        table = p.schedule()
        np.testing.assert_array_equal(table[:, 0], table[:, 7])
        np.testing.assert_array_equal(np.flatnonzero(table[:8, 0]) + 1, [1, 3, 5, 8])
        self.assertEqual((p.gap.age(table[:, 0]) == 2).sum(), 8)
        self.assertEqual((p.gap.age(table[:, 5]) == 2).sum(), 15)

    def test_original(self):
        rng = np.random.default_rng(34)
        a = rng.integers(0, 4, (64, 64))
        start = rng.integers(0, 4, 64)
        u = p.gap.choose(start, a, 0.38)
        v = p.choose(start, a, 0.38)
        for x, y in zip(u, v, strict=True):
            np.testing.assert_array_equal(x[..., 0], y[..., 5])

    def test_unseen(self):
        rng = np.random.default_rng(846)
        a = rng.integers(0, 4, (7, 64))
        start = rng.integers(0, 4, 7)
        u = p.choose(start, a, 0.33)
        for i in range(7):
            b = a.copy()
            b[:, ~p.schedule()[:, i]] ^= 2
            v = p.choose(start, b, 0.33)
            for x, y in zip(u, v, strict=True):
                np.testing.assert_array_equal(x[..., i], y[..., i])
