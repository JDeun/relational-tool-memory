import unittest

import numpy as np
import rtm_repair_sourceaudit_policy as src


class Decisions(unittest.TestCase):
    def test_one_call(self):
        decisions, post = src.actions()
        self.assertEqual(decisions.shape, (5, 2, 7))
        np.testing.assert_array_equal(decisions[:, 1, 0], [0, 0, 1, 1, 1])
        np.testing.assert_array_equal(decisions[:, 0, 0], [-1, -1, -1, 0, 0])
        np.testing.assert_array_equal(decisions[:, 0, 5], [-1, 0, 0, 0, 1])
        np.testing.assert_allclose(post[:, 0] + post[::-1, 1], 1)
        np.testing.assert_array_equal(
            src.selective(np.array([0.25, 0.5, 0.75])), [-1, 0, 1]
        )

    def test_visibility(self):
        d = src.io.load(src.prev.DEST, src.PINS[7096])
        a = src.observe(d)
        np.testing.assert_array_equal(a["liveChoice"][0], 1 - 2 * d["index"][:, 2])
        np.testing.assert_array_equal(a["liveChoice"][0], -a["liveChoice"][1])
        np.testing.assert_array_equal(
            a["agree"], np.broadcast_to(np.eye(2, dtype=bool), (8, 2, 2, 2, 2))
        )
        d["index"][:, 2] ^= 1
        b = src.observe(d)
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])

    def test_pair_mismatch(self):
        d = src.io.load(src.prev.DEST, src.PINS[7096])
        d["historyExample"][2, 0] = "missing"
        with self.assertRaises(ValueError):
            src.observe(d)
