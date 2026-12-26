"""Small hand cases for DOLPHIN. No experiment grid."""

import unittest

import rtm_repair_memodaydory_dolphin as dolphin


class DolphinTests(unittest.TestCase):
    def test_history(self):
        h = ((0,), (0,), (0,))
        # Full copying fixes the past R to zero. Before the transition
        # weights are (24, 0, 8, 0), followed by current likelihoods 3,1,1,3.
        self.assertEqual(dolphin.posterior((1,), 2, h), (3696, 176, 560, 240))
        self.assertEqual(dolphin.posterior((0,), 0, h), (2832, 464, 272, 1104))
        h = ((1, 1), (0, 1), (1, 0))
        self.assertEqual(dolphin.correct(h), ((0, 1), (0, 1), (1, 0)))
        self.assertEqual(dolphin.correct(dolphin.correct(h)), h)

    def test_cost_and_ties(self):
        tie = dolphin.decide([(16, 16), (8, 7), (8, 9), (8, 8), (8, 8)])
        self.assertEqual(tie["netNumerators"], (512, 512, 480))
        self.assertEqual(tie["denominator"], 1024)
        self.assertEqual(tie["choices"], (0, 1))
        self.assertEqual(tie["plan"], (0, 0))
        self.assertFalse(tie["uniquePlan"])
        # Joint answers 0 and 1 tie on value, but 1 has more individual hits.
        joint = dolphin.decide([(4, 3, 0, 3)] + [(4, 3, 0, 3), (0, 0, 0, 0)] * 3)
        self.assertEqual(joint["plan"], (0, 1))
        self.assertFalse(joint["uniquePlan"])

    def test_disjointness_and_replay(self):
        stop = dolphin.decide([(20, 12)] + [(10, 6)] * 4)
        probe = dolphin.decide([(18, 14), (11, 5), (7, 9), (9, 7), (9, 7)])
        either = dolphin.decide([(18, 14)] + [(11, 5), (7, 9)] * 2)
        self.assertEqual(probe["plan"], (1, 0, 1))
        self.assertEqual(either["choices"], (1, 2))
        old = {1: stop, 2: stop, 3: probe}
        new = {1: either, 2: probe, 3: stop}
        self.assertIsNone(dolphin.conflict(old, new))
        self.assertEqual(dolphin.verify_codes(old, new), (2, 2))
        new[2] = stop
        self.assertEqual(dolphin.verify_codes(old, new), (2, 3))
        self.assertIsNotNone(dolphin.conflict(old, new))
        self.assertIsNone(dolphin.conflict(old, new, "uniquePlan"))
        new[1] = dolphin.decide([(16, 16), (9, 7), (7, 9), (8, 8), (8, 8)])
        self.assertIsNotNone(dolphin.conflict(old, new, "uniquePlan"))
        self.assertIsNone(dolphin.conflict(old, new, "allBranchesStrict"))
        new[1] = probe
        self.assertIsNotNone(dolphin.conflict(old, new, "allBranchesStrict"))
