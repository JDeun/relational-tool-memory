import unittest

import rtm_repair_memodaydory_kinglet as f


class Kinglet(unittest.TestCase):
    def test_reference(self):
        rows = {f.CANDIDATE: [2, 1, 0, 1], "other": [0, 1, 0, 2]}
        result = f.paired(rows, [2, 1, 2, 2])
        self.assertEqual(result["other"], {"fixed_vs_arm": 1, "lost_vs_arm": 1})

    def test_equal_calls(self):
        arms = {name: {"calls": 2, "gap": 5, "loo_min": 1} for name in f.COMPARATORS}
        arms[f.CANDIDATE] = {"calls": 2}
        self.assertTrue(f.verdict(arms, True)["passed"])
        self.assertFalse(f.verdict(arms, False)["passed"])

    def test_loo_tie_rejects(self):
        arms = {name: {"calls": 3, "gap": 2, "loo_min": 0} for name in f.COMPARATORS}
        arms[f.CANDIDATE] = {"calls": 2}
        self.assertFalse(f.verdict(arms, True)["passed"])

    def test_excess_calls(self):
        arms = {name: {"calls": 2, "gap": 4, "loo_min": 2} for name in f.COMPARATORS}
        arms[f.CANDIDATE] = {"calls": 3}
        self.assertFalse(f.verdict(arms, True)["passed"])
