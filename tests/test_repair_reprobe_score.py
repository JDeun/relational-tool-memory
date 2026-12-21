import unittest

import numpy as np
import rtm_repair_reprobe_score as s


class Aggregation(unittest.TestCase):
    def test_marginal(self):
        a = np.ones((4, 2, 2, 9, 16), np.int8)
        a[:, :, 0] = 0
        mass = s.probabilities(a)
        np.testing.assert_array_equal(mass[1, 0, 0, :, :, 3, 1], [[18, 2], [4, 1]])
        self.assertTrue((mass.sum((3, 4)) == 25).all())
        with self.assertRaises(ValueError):
            s.probabilities(a + 1)

    def test_joint(self):
        from rtm_repair_reprobe_counts import totals

        rng = np.random.default_rng(7151)
        second = rng.integers(0, 2, (4, 2, 2, 9, 16), dtype=np.int8)
        second[:, :, :, :2] = -1
        d = rng.integers(-1, 2, (2, 4, 2, 2, 2, 9, 25, 128), dtype=np.int8)
        d[:, :, :, :, 1, :2] = d[:, :, :, :, 0, :2]
        state = rng.integers(0, 4, (4, 2, 2, 2, 9, 16), dtype=np.int8)
        state[:, :, :, 1, :2] = state[:, :, :, 0, :2]
        idx = rng.permutation(np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0))
        args = (
            d,
            state,
            second,
            idx,
            s.p.prev.first.old.old.old.MIX,
            np.array([True, False]),
        )
        got = s.evaluate(*args)
        from rtm_repair_reprobe_verify import realized

        np.testing.assert_array_equal(got["secondError"], realized(second, args[4]))
        np.testing.assert_array_equal(got["secondError"][:, :, :2], 0.0)
        self.assertTrue((got["secondError"][:, 0, 2:] == 0.2).all())
        for k, x in totals(*args).items():
            np.testing.assert_array_equal(got[k], x)
