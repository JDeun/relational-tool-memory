import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_paired as m


class TestPaired(unittest.TestCase):
    def setUp(self):
        self.parts = np.broadcast_to([5.0, 1.0, -1.0, 3.0], (2, 3, 9, 4))
        self.table = m.agreement(self.parts)

    def test_evidence(self):
        np.testing.assert_allclose(self.table[:, :, 0], self.table[:, :, 3], atol=1e-12)
        rows = np.array([[0, -1, 3], [-1, -1, -1], [2, 2, 3]])
        means = m.update(rows, self.table)
        np.testing.assert_allclose(means[..., 6], 0.5)
        np.testing.assert_allclose(means[1], 0.5)
        self.assertLess(means[2, 0, 0, 4], means[2, 0, 0, 5])
        for i, row in enumerate(rows):
            for a in range(7):
                x = row[row >= 0]
                if a == 5:
                    x = x[-1:]
                p = np.ones_like(m.GRID)
                for k in x:
                    p *= 1 + (2 * self.table[0, 0, a, k] - 1) * m.GRID
                    p /= p.sum()
                self.assertAlmostEqual(means[i, 0, 0, a], np.average(m.GRID, weights=p))
        bad, fixed = m.repair(rows, self.parts, means)
        np.testing.assert_array_equal(means, fixed)
        self.assertGreater(abs(means - bad).max(), 0.01)

    def test_skipped_query_cannot_affect_prediction(self):
        p = np.array([[[[0.0, 1.0]]]])
        active = np.array([[True, True, False]])
        yes = np.array([[False, True, False]])
        hist = np.array([[0, 1, 0]])
        ask = m.decisions(active, p)
        post = m.forecast(hist, yes, active, p, ask)
        np.testing.assert_allclose(
            post[0, :, 0, 0, 0], [[0.25, 0.25], [0.25, 0.25], [0, 0]]
        )
        np.testing.assert_allclose(post[0, :, 0, 0, 1], [[0, 1 / 3], [0, 1], [0, 0]])
        ask[:] = False
        with self.assertRaises(ValueError):
            m.forecast(hist, yes, active, p, ask)

    def test_bit_direction(self):
        c = np.array([[[0, 0, 1, 1, 0, 2]] * 5])
        past = np.array([[[1, 2], [2, 0], [1, 2], [2, 0], [1, 0]]])
        np.testing.assert_array_equal(
            m.completed(c, past, np.array([[1, 1, 0, 0, 0]], bool)), [[0, 1, 2, 3, -1]]
        )
        with self.assertRaises(ValueError):
            m.completed(c, past, np.ones((1, 5), bool))

    def test_skip_condition(self):
        with self.assertRaises(ValueError):
            m.update(np.array([[-2]]), self.table)
        with self.assertRaises(ValueError):
            m.prepare(np.array([[0, 1, 1, 0, 1, 2]]))
