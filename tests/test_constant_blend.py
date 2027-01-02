import unittest

import rtm_carry_online_budget_constant_blend as trial


class TestBlend(unittest.TestCase):
    def test_tangent(self):
        f = trial.feasible
        p = [-0.25, 1, -1]
        self.assertEqual(f({"a": (p, False)})["pointsOrOpenIntervals"], [[0.5, 0.5]])
        self.assertFalse(f({"a": (p, True)})["exists"])

    def test_gap(self):
        f = trial.feasible
        a = {"a": ([-0.55, 1, 0], True), "b": ([0.65, -1, 0], True)}
        self.assertEqual(f(a)["pointsOrOpenIntervals"], [[0.55, 0.65]])
        self.assertFalse(f({**a, "c": ([0.54, -1, 0], False)})["exists"])
        self.assertFalse(f({"a": ([0, 0, 0], True)})["exists"])

    def test_quadratic(self):
        a = trial.feasible({"a": ([0.1875, -1, 1], True)})
        self.assertEqual(
            a["pointsOrOpenIntervals"], [[0, 0], [0, 0.25], [0.75, 1], [1, 1]]
        )
