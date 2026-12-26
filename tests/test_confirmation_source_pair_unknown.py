import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_pair_unknown as rule


class TestUnknown(unittest.TestCase):
    def test_quadrature(self):
        q, w = rule.uniform()
        for k in range(33):
            self.assertAlmostEqual(np.dot(q**k, w), 1 / (1 + k), places=14)

    def test_uninformative(self):
        y = np.arange(32) % 2
        table = rule.events(np.full((10, 32, 2), 0.5), y, 3)
        np.testing.assert_allclose(table[:-1, ..., 0], 0.1356)
        np.testing.assert_allclose(table[:-1, ..., 1], 0.25)
        self.assertTrue((abs(table[-1] - table[0]) > 1e-5).any())

    def test_gold(self):
        y = np.arange(32) % 2
        pair = np.broadcast_to([0.0, 1.0], (10, 32, 2))
        events = {3: rule.events(pair, y, 3)}
        plan = rule.plan(events)
        stop, hit, _, _ = rule.trial.terminal(
            rule.trial.support(*rule.uniform()), sizes=(3,)
        )
        np.testing.assert_allclose(
            plan["stop"][-1], stop[rule.trial.MASK], rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(plan["hit"], hit, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(plan["policy"][0], plan["policy"][-1])
        self.assertLess(plan["priorError"].max(), 1e-12)

    def test_guards(self):
        with self.assertRaises(ValueError):
            rule.lookup(np.ones((9, 32, 2)), np.arange(32) % 2, 9)
