import unittest

import rtm_repair_memodaydory_kingfish as m


class SignChecks(unittest.TestCase):
    def test_normalized_covariance(self):
        self.assertAlmostEqual(m.moment((3, 0, 0), (2, 0, 0), 3), 1 / 3)
        self.assertAlmostEqual(m.moment((1, 0, 0), (-1, 1, 0)), -1 / 2)
        self.assertEqual(m.moment((0, 1, 0), None), 0)

    def test_no_observation(self):
        options = m.outcomes(-0.5, 0, 0, False)
        self.assertEqual(len(options), 4)
        row = m.optimize(options)
        self.assertEqual(row.joint[0].rules, ("+", "-"))
        self.assertEqual(row.pair, 0.375)
        self.assertEqual(row.unavoidable_loss, 0)
        self.assertEqual(row.chosen_loss, 0.25)

    def test_rule_sets_can_be_disjoint(self):
        row = m.optimize(m.outcomes(-0.4, 0.2, 0.1, True))
        self.assertEqual(row.marginal[0].rules, ("z", "z"))
        self.assertGreater(row.unavoidable_loss, 0)

    def test_single_fee(self):
        stop = m.optimize(m.outcomes(0, 0, 0, False))
        read = m.optimize(m.outcomes(0, 0.2, 0, True))
        c = m.compare(None, [stop, read], 0.075)
        self.assertEqual(c.joint, (0,))
        self.assertEqual(c.marginal, (1,))
        self.assertAlmostEqual(c.action_loss, 0.025)
        self.assertAlmostEqual(c.net_marginal[1], 1.025)

    def test_tolerance_and_order(self):
        self.assertEqual(m.best([0, m.TOL]), (0, 1))
        self.assertEqual(m.NAMES[:6], ("stop", "e1", "e2", "e3", "e1+e2", "e1-e2"))
