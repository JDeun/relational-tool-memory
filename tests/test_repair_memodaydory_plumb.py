"""Hand calculations for PLUMB."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_plumb as p


class PlumbTests(unittest.TestCase):
    def test_single_check(self):
        self.assertEqual(p.histories(F(1, 8), F(1, 4), 1, 1), (F(11, 16), F(5, 16)))

    def test_shared_polarity_and_independent_tools(self):
        a, h = F(1, 4), F(1, 2)
        self.assertEqual(
            p.histories(a, h, 1, 2),
            (F(5, 16), F(3, 16), F(3, 16), F(5, 16)),
        )
        self.assertEqual(p.histories(a, h, 2, 1), (F(1, 4),) * 4)

    def test_prior(self):
        self.assertEqual(p.prior(F(1, 5)), (F(1, 15),) * 15)
        small = F(1, 60)
        self.assertEqual(p.prior(F(4, 5)), (small, small, F(4, 15), small, small) * 3)

    def test_one_bit_posterior_integrates_sensor_error(self):
        # E[a] = 1/4, so P(1 | h) = 1/4 + h/2. Under the uniform
        # prior E[h^2] = 3/8, giving E[h | 1] = 1/4 + 3/8.
        one_bit = [p.histories(a, h, 1, 1) for a, h in p.WORLDS]
        self.assertEqual(tuple(p.posterior_means(one_bit, F(1, 5))), (F(3, 8), F(5, 8)))
        self.assertEqual(
            tuple(p.posterior_means(one_bit, F(1, 2))), (F(27, 64), F(37, 64))
        )

    def test_threshold_includes_both_endpoints(self):
        for x in (F(3, 8), F(5, 8)):
            self.assertEqual(p.decide(x, None), x)
            self.assertEqual(p.decide(x, F(1, 16)), x)
            self.assertEqual(p.decide(x, F(1, 8)), F(1, 2))

    def test_conditional_risk(self):
        self.assertEqual(p.risk((F(3, 4), F(1, 4)), (F(1, 4), F(1, 2)), 0), F(7, 64))

    def test_conditional_and_average_risk_changes(self):
        reference = [F(1, 8)] * 15
        risks = reference.copy()
        risks[2] = F(0)
        risks[5] = risks[0] = F(1, 4)
        comparison = p.compare(risks, reference)
        self.assertEqual(comparison["delta_half_mse"], F(-1, 24))
        self.assertEqual(comparison["delta_mse"], F(1, 120))
        self.assertEqual(comparison["worse"], [0, 5])
        self.assertFalse(comparison["both_lower"])


if __name__ == "__main__":
    unittest.main()
