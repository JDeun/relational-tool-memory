import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_stop_strength as s


class TestStrength(unittest.TestCase):
    def test_folding(self):
        idx, opp = s.mapping(s.ROWS)
        self.assertTrue((s.ROWS[idx, 2] >= 4).all())
        np.testing.assert_array_equal(8 - s.ROWS[:, 2], s.ROWS[opp, 2])
        np.testing.assert_array_equal(s.ROWS[idx, 1], s.ROWS[:, 1])
        np.testing.assert_array_equal(abs(s.ROWS[:, 2] - 4), s.ROWS[idx, 2] - 4)

    def test_teachers(self):
        x, u = s.teaching(True)
        y, v = s.teaching(False)
        self.assertEqual(len(x), 2448)
        self.assertTrue((u <= v + 1e-13).all())
        self.assertFalse(np.allclose(x, y))
        lookup = np.nonzero(
            (s.ROWS[:, 0] == 4) & (s.ROWS[:, 1] == 2) & (s.ROWS[:, 3] == 3)
        )[0]
        np.testing.assert_allclose(y[lookup], y[lookup[0]], rtol=0, atol=1e-13)

    def test_neutral(self):
        t = np.full(32, 0.5)
        loss = s.neutral(t)
        np.testing.assert_allclose(
            loss, (0.25 + 0.03 + 0.12 * 0.88) / 2, rtol=0, atol=1e-13
        )

    def test_group_splits(self):
        toy = np.broadcast_to(np.arange(len(s.RATES)), (2, 3, 9, 4, 2, len(s.RATES)))
        result = s.grouped(toy)
        self.assertEqual(result.shape, (2, 3, 4, 9, 4, 2))
        np.testing.assert_allclose(result[0, 0, :, 0, 0, 0], [1.5, 6.5, 13.5, 22.5])

    def test_gates(self):
        toy = np.full((2, 3, 4, 9, 4, 2), 0.12)
        toy[:, :, :, 0] = 0.10
        acc = np.full((2, 3, 4, 2), 0.95)
        np.testing.assert_array_equal(s.summarize(toy, acc)[1], True)
        toy[0, 1, 2, 0, 2, 0] += 0.0004
        acc[1, 2, 0, 1] = 0.85
        point = s.summarize(toy, acc)[1]
        self.assertFalse(point[0, 1, 2, 0])
        self.assertFalse(point[1, 2, 1, 0])
        self.assertTrue(point[0, 0, 0, 0])
