import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_burbot as m


class GaussianDesign(unittest.TestCase):
    def test_action_order(self):
        self.assertEqual(
            m.NAMES,
            (
                "stop",
                "e1",
                "e2",
                "e3",
                "e1+e2",
                "e1-e2",
                "e1+e3",
                "e1-e3",
                "e2+e3",
                "e2-e3",
            ),
        )

    def test_normalization(self):
        # Unit vectors e1+e2 and e1-e2 have identical loading on the first
        # target. The second is orthogonal to the sum-of-coordinates query.
        def post(v):
            return m.posterior_variances((0, 0, 0), Q(2), v)

        self.assertEqual(post((1, 1, 0)), (Q(5, 6), Q(7, 9)))
        self.assertEqual(post((1, -1, 0)), (Q(5, 6), Q(1)))
        self.assertEqual(post((3, 3, 0)), post((1, 1, 0)))

    def test_observed_axis(self):
        p = m.posterior_variances((1, 2, 5), Q(2), (1, 0, 0))
        self.assertEqual(p, (Q(2, 5), Q(3, 10)))
        self.assertEqual(
            m.posterior_variances((1, 2, 5), Q(2), (0, 0, 0)), (Q(1, 2), Q(1, 3))
        )

    def test_sign_formula(self):
        self.assertEqual(m.sign_hit(Q(1)), 0.5)
        self.assertAlmostEqual(m.sign_hit(Q(1, 2)), 0.75)
        self.assertAlmostEqual(m.sign_hit(Q(3, 4)), 2 / 3)
        self.assertEqual(m.sign_hit(Q()), 1.0)

    def test_once_only_fee(self):
        data = [
            m.ActionValue((Q(1), Q(1)), (0.5, 0.5)),
            m.ActionValue((Q(3, 4), Q(1)), (2 / 3, 0.5)),
        ]
        choice = m.compare((0, 0, 0), Q(2), data, Q(1, 5))
        self.assertEqual(choice.sign_opt, (0,))
        self.assertEqual(choice.mse_opt, (1,))
        self.assertAlmostEqual(choice.sign_regret, 1 / 30)
        self.assertEqual(choice.mse_regret, Q(1, 20))

    def test_tolerance(self):
        self.assertEqual(m.optima([0.0, m.TOL, 1.5 * m.TOL]), (1, 2))
