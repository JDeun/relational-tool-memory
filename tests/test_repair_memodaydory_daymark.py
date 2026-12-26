"""Hand-built DAYMARK examples only. No sweep of experimental conditions."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_daymark as dm


class DaymarkTests(unittest.TestCase):
    def test_shared_error_mixture(self):
        self.assertEqual(dm.error_pair(1, 1, F(0)), F(1, 16))
        self.assertEqual(dm.error_pair(1, 1, F(1, 2)), F(5, 32))
        self.assertEqual(dm.error_pair(1, 0, F(1, 2)), F(3, 32))
        self.assertEqual(dm.error_pair(1, 0, F(1)), 0)
        self.assertEqual(dm.error_pair(0, 0, F(1)), F(3, 4))

    def test_true_table_and_observations(self):
        initial, signals, truth = dm.observe(
            (0, 1), 0, 1, 1, (1, 0), 1, 0, 0, ((1, 1), (0, 0))
        )
        self.assertEqual(initial, (0, 1, 1, 1))
        self.assertEqual(signals, (0, 1, 1))
        self.assertEqual(truth, (1, 0))
        self.assertEqual((initial[2] ^ signals[0], initial[3] ^ signals[1]), (1, 0))
        self.assertEqual(
            dm.observe((1,), 1, 1, 0, (1,), 0, 1, 1, ((0, 1),)),
            ((1, 0, 1), (1, 1), (1,)),
        )

    def test_joint_objectives(self):
        rows = {((), (0, 0)): F(6, 15), ((), (0, 1)): F(5, 15), ((), (1, 1)): F(4, 15)}
        self.assertEqual(dm.terminal(rows, "H")[0], (0, 1))
        self.assertEqual(dm.terminal(rows, "J")[0], (0, 0))
        action, score = dm.terminal(rows, "balanced")
        self.assertEqual(action, (0, 1))
        self.assertEqual(
            (score.h, score.j, score.net("balanced")), (F(2, 3), F(1, 3), F(1, 2))
        )

    def test_action_ties(self):
        rows = {
            ((), (0, 0)): F(3, 10),
            ((), (0, 1)): F(1, 10),
            ((), (1, 0)): F(3, 10),
            ((), (1, 1)): F(3, 10),
        }
        self.assertEqual(dm.terminal(rows, "J")[0], (1, 0))
        rows[(), (0, 0)], rows[(), (0, 1)] = F(2, 10), F(3, 10)
        rows[(), (1, 0)], rows[(), (1, 1)] = F(4, 10), F(1, 10)
        self.assertEqual(dm.terminal(rows, "H")[0], (1, 0))
        tied = {((), (0,)): F(1, 2), ((), (1,)): F(1, 2)}
        self.assertEqual(dm.terminal(tied, "hit")[0], (0,))

    def test_zero_net_gain_stops(self):
        rows = {((0, 0), (0,)): F(31, 32), ((1, 0), (1,)): F(1, 32)}
        fixed, policies, first = dm.plan(rows, ("C1", "D"), "hit")
        self.assertEqual(first, "stop")
        self.assertEqual(fixed["C1"].net("hit"), fixed["none"].net("hit"))
        self.assertTrue(all(score.checks == 0 for score in policies.values()))

    def test_two_checks_for_and_with_early_stop(self):
        rows = {
            ((0, 0), (0,)): F(1, 4),
            ((0, 1), (0,)): F(1, 4),
            ((1, 0), (0,)): F(1, 4),
            ((1, 1), (1,)): F(1, 4),
        }
        result = dm.evaluate({(): rows}, ("C0", "D"), "hit")
        self.assertEqual(result["fixed"]["C0+D"]["checks"], 2)
        self.assertEqual(result["bestFixed"]["net"], F(15, 16))
        self.assertEqual(result["greedy"]["net"], F(3, 4))
        self.assertEqual(result["adaptiveFirst"], {"stop": 0, "C0": 1, "D": 0})
        self.assertEqual(result["adaptive"]["checks"], F(3, 2))
        self.assertEqual(result["adaptiveNetGain"]["bestFixed"], F(1, 64))

    def test_fixed_set_may_depend_on_initial_information(self):
        groups = {
            (0,): {((0, 0), (0,)): F(1, 8), ((1, 0), (1,)): F(1, 8)},
            (1,): {((0, 0), (0,)): F(3, 8), ((0, 1), (1,)): F(3, 8)},
        }
        result = dm.evaluate(groups, ("C1", "D"), "hit")
        self.assertEqual(result["bestFixed"]["net"], F(31, 32))
        self.assertEqual(
            result["adaptiveFirst"], {"stop": 0, "C1": F(1, 4), "D": F(3, 4)}
        )
        self.assertEqual(result["adaptiveNetGain"]["bestUnconditional"], F(1, 32))
        self.assertFalse(result["adaptiveStrictlyBetter"]["bestFixed"])


if __name__ == "__main__":
    unittest.main()
