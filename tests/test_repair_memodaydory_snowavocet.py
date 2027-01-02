import unittest

import numpy as np
import rtm_repair_memodaydory_snowavocet as r


class Margin(unittest.TestCase):
    def test_tie(self):
        s = np.ones((2, 8))
        s[0, 1] = 2
        j, on, count = r.rank(s, np.array([2, 2]), np.zeros(2))
        np.testing.assert_array_equal(j, [1, 0])
        self.assertEqual(on.tolist(), [True, False])
        self.assertEqual(count.tolist(), [5, 0])

    def test_exact(self):
        self.assertEqual(r.exact(), ["-3/5", "1/25", "187/8000"])
        self.assertEqual(len(r.trial(106599001)), 4)
