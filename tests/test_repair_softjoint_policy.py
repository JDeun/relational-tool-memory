import unittest

import numpy as np
import rtm_repair_softjoint_policy as p


class Edits(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7165)
        matches = (
            p.H[:, :, None, None] * np.array([1, -1])[None, None, :, None] * np.ones(16)
        )
        self.b = p.belief_table(rng.random((4, 16)), matches)
        self.s = np.repeat(np.arange(16), 8)
        self.m = rng.normal(size=(2, 4, 25, 128))

    def test_opposite(self):
        self.m[:, 1::2] = -self.m[:, ::2]
        d = p.decide(self.b, self.m, self.s)
        np.testing.assert_array_equal(d[..., 1, :, :], d[..., 2, :, :])

    def test_hard_permutation(self):
        x = np.zeros_like(self.b)
        x[..., 2] = 1
        d = p.decide(x, self.m, self.s)
        np.testing.assert_array_equal(
            d[:, :, 0, 0, 0, 0], np.sign(self.m[:, [2, 3, 0, 1]])
        )

    def test_matched_control(self):
        self.b[0, 0, 0, 0, 1, 1] = [0, 1, 0, 0]
        with self.assertRaises(ValueError):
            p.decide(self.b, self.m, self.s)

    def test_readout_order(self):
        x = np.zeros((2, 40, 128, 2, 2))
        x[:, :, :, 0, 0] = np.arange(40)[None, :, None]
        fixed = {"readers": np.ones((6, 12, 128)), "signal": np.full((8, 128), 2.0)}
        y = p.scores(fixed, x)
        self.assertEqual(y.shape, (2, 4, 25, 128))
        np.testing.assert_array_equal(y[0, :, 24, 0], [3, 27, 28, 29])
        np.testing.assert_array_equal(
            y[0, 3, 13:23, 0], [0, 1, 4, 16, 64, 2, 2, 8, 32, 128]
        )
