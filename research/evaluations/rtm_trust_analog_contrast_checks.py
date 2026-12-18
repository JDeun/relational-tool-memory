"""R1844. Check the odds identity, missing support, and paired resampling."""

import unittest

import numpy as np
import rtm_trust_analog_contrast as test


class Contrast(unittest.TestCase):
    def test_constant_shift(self):
        j = np.ones((2, 4, 4, 2)) / 8
        j[1, 1, 1:3] = 0
        s = np.zeros((8, 4, 4))
        s[..., 1] = np.arctanh(0.5)
        s[..., 2] = -s[..., 1]
        stage = np.array([[1, 2], [1, 2]])
        cost, d, missing = test.events(j, s, stage)
        np.testing.assert_allclose(d, np.log(2))
        np.testing.assert_allclose(
            cost, [[1 / 9, 0.9 * 4 / 9 + 0.1 * 0.25], [1 / 9, 4 / 9]]
        )
        np.testing.assert_array_equal(missing, [[0, 1], [0, 0]])

    def test_balanced(self):
        stage = np.array([[1, 1], [2, 3]])
        z = np.zeros_like(stage)
        q = np.full(stage.shape, 0.25)
        a = test.compare(
            stage,
            {"q": (q, z, z), "trial": ((stage == 2) * 0.5, stage == 1, z)},
            np.array([[1, 1], [2, 0], [0, 2]]),
        )
        self.assertEqual(a["skipped"], 2)
        t = a["arms"]["trial"]
        self.assertEqual(t["contrast"], 1)
        self.assertEqual(t["gain"], 0)
        self.assertEqual(t["bounds"], [0, 0])
