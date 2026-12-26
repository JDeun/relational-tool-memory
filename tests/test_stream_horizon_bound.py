import itertools
import unittest

import numpy as np
import rtm_carry_online_budget_stream_horizon_bound as m


class Bound(unittest.TestCase):
    def test_dominance(self):
        a, b, c, t = m.oracle(
            np.array([0.1, 0.2, 0.2, 0.1, 0.1, 0.1, 0.3, 0.3]),
            np.array([2, 2, 1, 3, 2, 3, 2, 2]),
            np.array([1, -2, 4, 2, 0, -1, -2, -1]),
        )
        np.testing.assert_array_equal(a, [-2, 4, -1, -1])
        np.testing.assert_array_equal(b, [1, 4, 0, -1])
        np.testing.assert_array_equal(c, [0, 1, 0, 1])
        np.testing.assert_array_equal(t, [0, 0, 0, 1])

    def test_exhaustive(self):
        for dl, dr, hl, hr in itertools.product([0.1, 0.6], [0.1, 0.6], [1, 2], [1, 2]):
            x = np.array([dl, dr])
            y = np.array([hl, hr])
            for v in (np.array([-8, 1]), np.array([1, -8])):
                a, b, _, _ = m.oracle(x, y, v)
                for i in (0.01, 1, 100):
                    self.assertGreaterEqual(a[0], v[(x + i * y).argmax()])
                self.assertEqual(a[0], m.oracle(x[::-1], y[::-1], v[::-1])[0][0])
                self.assertEqual(b[0], 1)

    def test_invalid(self):
        for n in (1, 2):
            with self.assertRaises(ValueError):
                m.oracle(
                    np.zeros(n),
                    np.ones(n),
                    np.full(n, np.nan) if n == 2 else np.zeros(n),
                )

    def test_path_projection_keeps_model_list(self):
        x = m.Study.__new__(m.Study)
        original = [object()]
        x.selected = original
        x.it = (0, 0)
        x.visits = np.zeros((4, 2, 2, 2, 2), int)
        x.reward = np.zeros((4, 2, 2, 2, 256, 9))
        x.index = np.array([0, 0, 1])
        x.projection(
            "usual/alarm/initial", 0, 0, np.array([True, True, False]), None, None, None
        )
        self.assertIs(x.selected, original)
        x.weight(np.array([[1.0, 2.0]]), np.ones(2), None)
        self.assertEqual(x.reward.sum(), 0.6)
