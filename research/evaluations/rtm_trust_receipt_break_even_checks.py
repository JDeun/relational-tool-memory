"""Exercise open, closed, and empty affine noise intervals."""

import unittest

import numpy as np
import rtm_trust_receipt_break_even as study


class BreakEvenTests(unittest.TestCase):
    def test_edges(self):
        self.assertIsNone(study.interval([(0.0, 0.0)]))
        self.assertIsNone(study.interval([(1.0, -3.0), (-1.0, 3.0)]))
        one = study.interval([(1.0, -3.0), (-1.0, 3.0)], strict=False)
        self.assertEqual(
            one,
            {"lower": 0.25, "upper": 0.25, "includeLower": True, "includeUpper": True},
        )
        self.assertIsNone(study.interval([(-2.0, 1.0)]))
        self.assertEqual(study.interval([(0.1, 0.1)])["upper"], 0.5)

    def test_random_grid(self):
        rng = np.random.default_rng(181201)
        t = np.linspace(0, 0.5, 1001)
        for strict in (False, True):
            for _ in range(300):
                gains = rng.normal(size=(3, 2))
                region = study.interval(gains, 0.0005, strict)
                direct = (1 - t) * gains[:, :1] + t * gains[:, 1:]
                expected = direct.min(0) > 0.0005 if strict else direct.min(0) >= 0.0005
                if region is None:
                    self.assertFalse(expected.any())
                else:
                    low, high = region["lower"], region["upper"]
                    a = t >= low if region["includeLower"] else t > low
                    b = t <= high if region["includeUpper"] else t < high
                    np.testing.assert_array_equal(a & b, expected)
