import unittest
from copy import deepcopy

import rtm_carry_online_budget_confirmation_source_order_audit as m


class Compare(unittest.TestCase):
    def initial(self):
        entry = {
            "current": 0.25,
            "timing": 0.625,
            "selectedWithCost": 0.25,
            "gainVsNoProbe": 0,
        }
        return {
            "primary": True,
            "pass": False,
            "seeds": [
                {"arms": {a: entry.copy() for a in m.check.ARMS}} for i in range(3)
            ],
        }

    def test_both_metrics(self):
        x = self.initial()
        y = deepcopy(x)
        for seed in y["seeds"]:
            seed["arms"]["hidden"].update(current=0.23, timing=0.62)
        self.assertTrue(m.paired(x, y)["improved"])
        self.assertFalse(m.paired(x, y)["pass"])
        y["seeds"][1]["arms"]["hidden"]["timing"] = 0.625
        self.assertFalse(m.paired(x, y)["improved"])

    def test_direct_is_fixed(self):
        x = self.initial()
        y = deepcopy(x)
        y["seeds"][1]["arms"]["fitted"]["current"] = 0.23
        with self.assertRaises(AssertionError):
            m.paired(x, y)
