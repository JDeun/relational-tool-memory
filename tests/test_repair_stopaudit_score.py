import unittest

import numpy as np
import rtm_repair_stopaudit_score as s


class Budget(unittest.TestCase):
    def test_hull(self):
        z = np.zeros((5, 5, 2, 3, 68))
        prior = {
            "mean": np.zeros((5, 5, 2, 7, 68)),
            "wrong": np.tile([0.25, 0.2, 0, 0, 0, 0, 0.1], (5, 5, 1)),
        }
        a = {
            "usage": np.tile(np.eye(3), (5, 5, 1, 1)),
            "mean": z,
            "wrong": np.zeros((5, 5, 3)),
        }
        r = s.compare(a, prior, np.ones(2, bool))
        np.testing.assert_allclose(r["bestWrong"], [0.25, 0.175, 0.1])
        prior["wrong"][:, :, 1] = 0.125
        r = s.compare(a, prior, np.ones(2, bool))
        np.testing.assert_allclose(r["bestWrong"], [0.25, 0.125, 0.1])
        np.testing.assert_array_equal(r["accept"], [True, True, False])
        self.assertFalse(r["accepted"].any())

    def test_no_calls(self):
        z = np.zeros((17, 4, 2, 2, 2, 3, 16), np.int8)
        state = z + np.arange(4)[None, :, None, None, None, None, None]
        args = (
            z,
            state,
            np.zeros((2, 4, 68, 128)),
            np.full((5, 5, 17), 1 / 17),
            np.repeat(list(np.ndindex(8, 2, 2)), 4, 0),
        )
        out = s.integrate(*args)
        np.testing.assert_allclose(out["wrong"][0], 0.2)
        np.testing.assert_allclose(out["usage"][..., 0], 1)
        np.testing.assert_allclose(out["mean"], 0.5)
