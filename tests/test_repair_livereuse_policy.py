import unittest

import numpy as np
import rtm_repair_livereuse_policy as p


class Feedback(unittest.TestCase):
    def test_table(self):
        self.assertEqual(p.rules().shape, (3, 3, 3))
        for pair, target in [
            ([-1, -1], [-1] * 3),
            ([-1, 0], [1, -1, -1]),
            ([-1, 1], [1, 1, 0]),
            ([0, 0], [1, 1, 0]),
            ([1, 0], [1] * 3),
        ]:
            row = p.decide(np.array(1), np.array(pair), np.ones(2), p.rules())
            np.testing.assert_array_equal(row, target)

    def test_symmetry(self):
        a = np.array([1, -1])
        x = np.array([[1, 0], [1, -1]])
        y = np.array([[1, 1], [-1, 1]])
        np.testing.assert_array_equal(
            p.decide(a, x, y, p.rules()), p.decide(-a, x, -y, p.rules())
        )

    def test_exclude_future(self):
        with self.assertRaises(ValueError):
            p.decide(np.array(1), np.zeros(3), np.ones(3), p.rules())
        with self.assertRaises(ValueError):
            p.decide(np.array(1), np.ones(2), np.zeros(2), p.rules())
