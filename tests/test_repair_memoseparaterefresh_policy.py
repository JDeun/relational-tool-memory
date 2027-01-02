import unittest

import numpy as np
from rtm_repair_memoseparaterefresh_policy import policy


class TestRefresh(unittest.TestCase):
    def test_history(self):
        pairs = [(i, j) for i in range(13) for j in range(13)]

        def profile(i, j):
            return 1 if abs(i - j) < 2 else 2 * int(i < j)

        x = {
            "use": np.array([[k < max(i, j) for k in range(13)] for i, j in pairs]),
            "profile": [profile(i, j) for i, j in pairs],
        }
        y = policy(x)
        for idx, (i, j) in enumerate(pairs):
            for k in range(13):
                self.assertEqual(
                    y["after"][idx, k].tolist(), [profile(k, j), profile(i, k)]
                )
        x["use"][0, 0] = True
        with self.assertRaises(AssertionError):
            policy(x)
