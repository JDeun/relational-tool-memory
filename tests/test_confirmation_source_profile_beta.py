import unittest
from fractions import Fraction
from math import factorial, gamma
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_source_profile_beta as m


def reference(n, k, old, recent):
    def beta(a, b):
        if isinstance(k, int):
            return Fraction(factorial(a - 1) * factorial(b - 1), factorial(a + b - 1))
        return gamma(a) * gamma(b) / gamma(a + b)

    def terms(k):
        def evidence(h, t):
            return beta(1 + h + k, 1 + t - h + n - k)

        common = evidence(old + recent, 12)
        return (
            common,
            evidence(recent, 4),
            (common + evidence(8 - old + recent, 12)) / 2,
        )

    return [float(a / (a + b)) for a, b in zip(terms(k), terms(n - k), strict=True)]


class BetaControl(unittest.TestCase):
    def test_exact_integer_and_fractional_inputs(self):
        self.assertEqual(m.MODES, ("all", "recent", "mixed"))
        k = [0, 1, 3, 6, 7, 0.125, 2.4, 6.875]
        out = m.predict(
            7, np.array(k)[:, None, None], np.arange(9)[:, None], np.arange(5)
        )
        self.assertEqual(out.shape, (len(k), 9, 5, 3))
        self.assertEqual(out.dtype, np.float64)
        for i, old, recent in np.ndindex(len(k), 9, 5):
            np.testing.assert_allclose(
                out[i, old, recent], reference(7, k[i], old, recent), atol=5e-15, rtol=0
            )

    def test_reversal_and_normalization_order(self):
        got = m.predict(6, 5, 8, 3)
        alt = m.predict(6, 5, 0, 3)
        self.assertEqual(got.shape, (3,))
        np.testing.assert_array_equal(got[1:], alt[1:])
        self.assertGreater(abs(got[2] - (got[0] + alt[0]) / 2), 0.01)
        np.testing.assert_allclose(got + m.predict(6, 1, 8, 3), 1, atol=1e-14, rtol=0)
        np.testing.assert_allclose(got + m.predict(6, 5, 0, 1), 1, atol=1e-14, rtol=0)
        np.testing.assert_array_equal(m.predict(11, 5.5, 3, 4), 0.5)

    def test_repeated_count_fast_path_and_large_n(self):
        k = np.array([0, 13.5, 1e8])[:, None]
        old, recent = np.indices((9, 5))
        args = np.int64(10**8), k, np.tile(old.ravel(), 8), np.tile(recent.ravel(), 8)
        with patch.object(m, "CHUNK", 11):
            small = m.predict(*args)
        with patch.object(m, "CHUNK", 500):
            large = m.predict(*args)
        np.testing.assert_allclose(small, large, atol=1e-14, rtol=0)
        self.assertTrue(((0 <= large) & (large <= 1)).all())
        self.assertEqual(m.predict(1, [], 0, 0).shape, (0, 3))

    def test_invalid_inputs(self):
        args = [7, 2.5, 6, 2]
        for i, bad in (
            (0, 0),
            (0, 1.5),
            (0, True),
            (0, [7]),
            (1, np.nan),
            (1, 8),
            (1, -0.5),
            (1, np.inf),
            (1, 2j),
            (2, 9),
            (2, -1),
            (2, 0.6),
            (3, 5),
            (3, -1),
            (3, np.nan),
            (3, True),
        ):
            trial = args.copy()
            trial[i] = bad
            with self.subTest(i=i), self.assertRaises(ValueError):
                m.predict(*trial)
        with self.assertRaises(ValueError):
            m.predict(7, [1, 2, 3], [0, 1], 1)


if __name__ == "__main__":
    unittest.main()
