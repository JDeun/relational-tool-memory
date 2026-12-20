import unittest

import rtm_carry_online_budget_confirmation_source_recheck as m


class Gates(unittest.TestCase):
    def test_inclusive_failures(self):
        scores = {k: {"current": 0.24, "timing": 0.62} for k in m.ARMS}
        scores["hidden"].update(current=0.23, timing=0.61)
        self.assertTrue(m.gates(scores)["pass"])
        scores["fitted"]["timing"] = 0.61
        self.assertFalse(m.gates(scores)["pass"])
        self.assertTrue(m.gates(scores)["primary"])
        scores["reset"]["current"] = 0.23
        self.assertFalse(m.gates(scores)["primary"])

    def test_timing(self):
        scores = {k: {"current": 0.25, "timing": 0.63} for k in m.ARMS}
        scores["hidden"].update(current=0.23, timing=0.625)
        self.assertFalse(m.gates(scores)["primary"])
        self.assertFalse(m.gates(scores)["pass"])
