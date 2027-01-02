import unittest

import numpy as np
import rtm_repair_memowitness_policy as p


class Witness(unittest.TestCase):
    def test_blind(self):
        runs = np.array(
            [
                [
                    ["(2, 7, 11)", "20", "12345"],
                    ["(3, 9, 14)", "26", "26"],
                    ["?", "x", "y"],
                ]
            ]
        )
        w = p.compare(runs)
        self.assertEqual(w[0, 0, 0, 0, 0], -1)
        self.assertEqual(w[0, 0, 1, 0, 0], 1)
        self.assertEqual(w[0, 1, 0, 1, 1], 1)
        np.testing.assert_array_equal(w[0, 0, :, :, 1], 0)
        runs[:, 2] = "(1,2)"
        np.testing.assert_array_equal(w, p.compare(runs))

    def test_choice(self):
        actual = p.decisions(np.array([-1, 0, 1]))
        np.testing.assert_array_equal(actual[..., 0], [[0, 0, 0], [0, 0, 1], [1, 1, 1]])
        np.testing.assert_array_equal(actual[..., 2], actual[::-1, :, 0])

    def test_read(self):
        ep = np.ones((3, 64, 2, 2, 2, 2, 2, 10))
        ep[..., 1, :] = -1
        choice = p.decisions(np.ones((64, 2, 2, 2, 2)))
        b, c = p.votes(ep, np.ones(ep.shape[:-2]), choice)
        np.testing.assert_array_equal(b, 1)
        np.testing.assert_array_equal(
            c[0, 0, 0, 0, 0, 0, 0], [-1, 1, 1, -1, 1, -1, -1, -1, -1, -1, 1, 1, -1]
        )
        self.assertEqual(c.shape, (3, 64, 2, 2, 2, 2, 3, 13))
