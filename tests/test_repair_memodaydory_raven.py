import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_raven as raven


class TestRaven(unittest.TestCase):
    def setUp(self):
        # Every port is 3/4 reliable after smoothing. W is first and U is inverted.
        self.fit = {
            "ports": [
                {"mask": abs(m), "sign": -1 if m < 0 else 1, "correct": 4, "total": 5}
                for m in (-4, 5, -6, 8, -13, 13, 12, 14)
            ]
        }
        self.state = raven.encode(self.fit, F(1, 4), (1, 1, -1, 1, 1, 1))

    def test_permuted_axes_and_switch_prior(self):
        half = F(1, 2)
        self.assertEqual(self.state, (half, half, -half, F(4, 5), -half, 1))
        self.assertTrue(all(isinstance(x, F) for x in self.state))

    def test_answer_moments_and_copy(self):
        rows = raven.masses(self.fit, self.state)
        # Conditioning on U gives E[I]=1/8 and leaves J and W unchanged.
        self.assertEqual(rows[0], [F(11, 32), F(3, 16), F(9, 32), F(3, 16)])
        self.assertEqual(rows[1], [0] * 4)
        self.assertEqual(rows[2], rows[0])
        self.assertTrue(all(isinstance(x, F) for row in rows for x in row))

    def test_independent_branch_normalization_and_float(self):
        state = (*self.state[:5], F(-1))
        rows = raven.masses(self.fit, state)
        self.assertEqual(sum(rows[2]), F(15, 32))
        for r in (1, 3, 5):
            self.assertEqual([a + b for a, b in zip(rows[r], rows[r + 1])], rows[0])
        approx = raven.masses(self.fit, list(map(float, state)))
        for row, ref in zip(approx, rows, strict=True):
            for actual, expected in zip(row, ref, strict=True):
                self.assertIsInstance(actual, float)
                self.assertAlmostEqual(actual, float(expected))

    def test_missing_control_axis_rejected(self):
        self.fit["ports"][1]["mask"] = 4
        with self.assertRaises(ValueError):
            raven.encode(self.fit, F(1, 4), (1, 1, -1, 1, 1, 1))
