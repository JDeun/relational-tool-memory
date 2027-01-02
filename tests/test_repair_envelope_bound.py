import unittest
from fractions import Fraction

import numpy as np
import rtm_repair_envelope_bound as target


class EnvelopeTest(unittest.TestCase):
    def test_constant_and_coincident_answers(self):
        x = np.array([[1, -1], [-1, 1], [0, 0], [1, 1], [-1, -1]], float)
        rate, _, signs, _ = target.optimize(x, np.ones(5), 0.3, 0.8, 0.2)
        np.testing.assert_array_equal(signs[:, :3], np.tile([1, -1, 0], (6, 1)))
        np.testing.assert_array_equal(signs[:, 3], -signs[:, 4])
        np.testing.assert_allclose(rate, 0.61375)

    def test_narrow_open_interval(self):
        h = np.array([[1.0, 0.0], [2.0, 0.0]])
        # Only (EPS/2, EPS] has the favorable tie on the first component alone.
        rate, chosen, signs, _ = target.optimize(
            h, np.array([-1.0, 1.0]), 1.0, 0.0, 0.0
        )
        self.assertEqual(Fraction(chosen[1]), target.EPS * 3 / 4)
        np.testing.assert_array_equal(signs[1], [0, 1])
        self.assertAlmostEqual(rate[1], 0.61375 + 0.21375 / 2)
        self.assertEqual(rate[0], rate[2])

    def test_witness_and_interval_order(self):
        values = np.array([[1, 1], [0.1, -0.3], [0.7, 0.8], [-0.7, -0.3], [0, 0]])
        w = np.array([-0.75, 0.1, 0.8, -0.25, 0.5])
        rates, picks, signs, _ = target.optimize(values, w, 0.75, 0.25, 0.5)
        for k, f in enumerate(picks):
            r = Fraction(f)
            exact = [
                r * Fraction(float(x)) - (1 - r) * Fraction(float(y)) for x, y in values
            ]
            expected = [int(x > target.EPS) - int(x < -target.EPS) for x in exact]
            np.testing.assert_array_equal(signs[k], expected)
            self.assertAlmostEqual(
                rates[k], 0.61375 + 0.21375 * np.dot(expected, w) / len(w)
            )
        self.assertEqual(Fraction(picks[0]), Fraction(1, 4))
        self.assertGreaterEqual(rates[4], max(rates[:4]))
        self.assertGreaterEqual(rates[5], rates[4])

    def test_reject_invalid_weight_or_data(self):
        for p in (np.nan, 1.0001, -0.1):
            with self.assertRaises(ValueError):
                target.optimize(np.ones((4, 2)), np.ones(4), p, 0.5, 0.6)
        with self.assertRaises(ValueError):
            target.optimize(np.ones((4, 2)), np.ones(3), 0.1, 0.9, 0.2)
