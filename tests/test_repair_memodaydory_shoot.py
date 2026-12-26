"""Tiny hand-authored inputs only. Never run the registered experiment."""

import unittest

try:
    import numpy as np
except ModuleNotFoundError:
    np = None
else:
    import rtm_repair_memodaydory_shoot as shoot


@unittest.skipIf(np is None, "requires NumPy")
class Shoot(unittest.TestCase):
    def setUp(self):
        self.keys = np.array(
            [[[1, 0], [0, 1], [0.6, 0.8]], [[-0.8, 0.6], [1, 0], [0, -1]]]
        )
        self.values = np.array(
            [
                [[1.0, 2.0], [-1.0, 0.0], [0.4, -0.5]],
                [[3.0, 1.0], [2.0, -1.0], [-1.0, 3.0]],
            ]
        )
        self.queries = np.array([[0.6, -0.8], [0.8, 0.6]])

    def test_neutral(self):
        for mode in shoot.MODES:
            for values, beta in ((self.values, 0.0), (np.zeros_like(self.values), 0.7)):
                result = shoot.compare(self.keys, values, self.queries, mode, beta, 0.6)
                self.assertTrue(result["expandedExact"])
                self.assertEqual(result["reverseMaxAbsError"], 0.0)

    def test_nonorthogonal_history_and_reverse(self):
        for mode in shoot.MODES:
            result = shoot.compare(
                self.keys, self.values, self.queries, mode, 0.65, 0.73
            )
            self.assertTrue(result["expandedExact"])
            self.assertEqual(result["reverseChanged"], mode != "fixed")
            self.assertGreaterEqual(
                result["reverseMaxAbsError"], result["reverseMeanAbsError"]
            )

    def test_hand_update(self):
        # Residual (3,4). The strong gate divides both coordinates by 26.
        state = np.array([[2.0, 1.0], [5.0, 3.0]])
        key = np.array([0.0, 1.0])
        y, r = shoot.update(state, key, np.array([8.0, 7.0]), 0.25, "strong")
        np.testing.assert_array_equal(r, [3.0, 4.0])
        np.testing.assert_allclose(y, [[2, 1], [5 + 3 / 104, 3 + 4 / 104]])

    def test_off_grid_derivative(self):
        for mode in shoot.MODES:
            self.assertLess(shoot.local_rate(0.375, 0.4, mode)["absError"], 1e-10)

    def test_reject_bad_key(self):
        with self.assertRaises(ValueError):
            shoot.compare(2 * self.keys, self.values, self.queries, "fixed")
