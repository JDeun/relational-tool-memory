import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_spray as s


class SprayTest(unittest.TestCase):
    def test_shared_shift(self):
        w = (Q(1), Q(0), Q(0))
        shifted = s.deploy(w, Q(1, 4))
        self.assertEqual(shifted, (Q(1, 4), 0, Q(1, 12)))
        self.assertEqual(s.mean(shifted), Q(3, 8))
        self.assertEqual(s.mean(s.deploy(w, Q(1, 2))), Q(1, 2))

    def test_mismatch(self):
        prior = (Q(1, 3),) * 3
        t = s.tree(prior)
        self.assertEqual(sum(t["1"]), Q(1, 2))
        self.assertEqual(s.mean(t["1"]), Q(15, 32))
        self.assertEqual(t["01"], t["10"])
        self.assertEqual(sum(sum(w) for path, w in t.items() if len(path) == 2), 1)

    def test_tie_and_one_followup(self):
        def reward(path, net):
            mass = Q(1, 2 ** len(path))
            return s.Payoff(
                net * mass,
                len(path) * mass,
                Q(0),
                tuple(mass if i == len(path) else 0 for i in range(3)),
            )

        pay = {key: reward(key, 1) for key in ("", "0", "1", "00", "01", "10", "11")}
        totals, action = s.decide(pay)
        self.assertFalse(any(action.values()))
        self.assertEqual(totals["adaptive"].depths, (1, 0, 0))
        pay["11"] = reward("11", 2)
        totals, action = s.decide(pay)
        self.assertEqual(action, {"": True, "0": False, "1": True})
        self.assertEqual(totals["adaptive"].depths, (0, Q(1, 2), Q(1, 2)))
        self.assertEqual(totals["adaptive"].context, Q(3, 2))
        self.assertEqual(totals["adaptive"].net, Q(5, 4))

    def test_cost_at_stop(self):
        weights = (Q(0), Q(1, 4), Q(0))
        curve = {Q(1, 2): (Q(1, 4), Q(3, 4), Q(1, 8))}
        outcome = s.stop(weights, 2, 8, curve)
        self.assertEqual(outcome.net, Q(63, 64))
        self.assertEqual(outcome.downstream, Q(1, 4))
        self.assertEqual(outcome.context, Q(1, 2))

    def test_ranges(self):
        self.assertEqual(s.ranges([0, 1, 3, 5, 6]), [[0, 1], [3, 3], [5, 6]])
