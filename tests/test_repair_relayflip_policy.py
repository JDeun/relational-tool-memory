import unittest

import numpy as np
import rtm_repair_relayflip_policy as src


class Flip(unittest.TestCase):
    def test_cancels_prompt_specific_offset(self):
        y = src.read.targets(np.arange(64) % 2)
        h = np.broadcast_to(y, (5, *y.shape)).copy()
        h[:, :, :2] += np.arange(64).repeat(16)[None, :, None] - 32
        h[-1, :, :2] = 0
        score, bits, roles = src.predict(h, np.array([[0.8, -5 / 6], [0.59, 0.1]]))
        for i in [0, 1, 2, 3, 4, 6]:
            np.testing.assert_array_equal(bits[i], y[:, :2])
            np.testing.assert_array_equal(roles[i], y[:, 2])
            np.testing.assert_array_equal(score[i], score[6])
        np.testing.assert_array_equal(bits[5], y[:, :2] * [1, -1])
        np.testing.assert_array_equal(bits[7], 0)

    def test_rejects_incomplete(self):
        with self.assertRaises(ValueError):
            src.predict(np.zeros((4, 1024, 3)), np.ones((2, 2)))
