import unittest

import numpy as np
import rtm_repair_useagain_score as s


class Use(unittest.TestCase):
    def test_branches(self):
        rng = np.random.default_rng(7217)
        b = rng.integers(-1, 2, (2, 4, 68, 128))
        x = rng.integers(-1, 2, (2, 4, 81, 128))
        x[:, :, 0] = b[:, :, 13]
        r = s.routed(b, x)
        for n, j in enumerate((13, 45, 46)):
            np.testing.assert_array_equal(r[:, :, n, 0], b[:, :, j])
        for j in range(81):
            np.testing.assert_array_equal(r[:, :, 1, j + 1], x[:, :, 9 * (j // 9)])
            np.testing.assert_array_equal(r[:, :, 0, j + 1], b[:, :, 13])
        x[0, 0, 0, 0] += 1
        with self.assertRaises(ValueError):
            s.routed(b, x)

    def test_joint(self):
        state = np.zeros(s.p.PATH, np.int8)
        b = np.zeros((2, 4, 68, 128), np.int8)
        x = np.zeros((2, 4, 81, 128), np.int8)
        idx = np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
        m = state.copy()
        m[..., 8:] = 2
        state[..., 8:] = 1
        r = s.evaluate(
            idx, b, x, state, np.full((5, 5, 17), 1 / 17), m, np.ones(2, bool)
        )
        np.testing.assert_allclose(r["usage"][0, 0], [0.5, 0, 0.5])
        np.testing.assert_allclose(r["correctMass"][0, 0], [0.5, 0, 0])
        self.assertFalse(r["both"])
