import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_shift as m


class TestShift(unittest.TestCase):
    def test_weights(self):
        w = m.weights(0.25)
        np.testing.assert_array_equal(
            w, [[9 / 16, 3 / 16, 3 / 16, 1 / 16], [0.75, 0, 0, 0.25]]
        )
        for r in m.RATES:
            w = m.weights(r)
            np.testing.assert_allclose(w.sum(1), 1)
            np.testing.assert_allclose(w[:, 2:].sum(1), r)
            np.testing.assert_allclose(w[:, 1::2].sum(1), r)

    def test_crossing_all(self):
        a = np.full((101, 2, 3), 0.001)
        a[:19, 1, 1] = 0.00099
        self.assertEqual(m.crossing(a), 19)
        self.assertIsNone(m.crossing(0 * a))

    def test_equivalent_controls(self):
        data = np.full((2, 101, 2, 3, len(m.ARMS)), 0.05)
        y = m.summarize(data, np.full((2, 101), 0.05))
        self.assertTrue(y["fixedWithin"])
        self.assertFalse(y["beatsTwoWeights"])
        self.assertEqual(y["firstWorsePct"], [None, None])
        with self.assertRaises(ValueError):
            m.summarize(data, np.ones((2, 101)))

    def test_reference_in_historical_order(self):
        c = np.array([[0, 1, 0, 1, 0, i] for i in (0, 2, 2) for _ in range(4)])
        sent = np.array([[-1, -1]] * 4 + [[0, 0]] * 4 + [[1, 0]] * 2 + [[0, 1]] * 2)
        y = np.array([[1, 0]] * 8 + [[1, 2], [2, 0]] * 2)
        law = np.stack([m.weights(r) for r in m.RATES], axis=1)
        v, _ = m.reference(c, sent, y, law)
        np.testing.assert_allclose(v[:, [0, -1], 1], 0.04)
        np.testing.assert_allclose(v[:, 50, 1], [0.25, 1 / 9 + 0.04])
        sent[-1] = [0, 0]
        with self.assertRaises(ArithmeticError):
            m.reference(c, sent, y, law)
