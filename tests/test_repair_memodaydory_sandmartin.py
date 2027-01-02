import unittest

import rtm_repair_memodaydory_sandmartin as m


class TestGate(unittest.TestCase):
    def test_conjunction(self):
        prices = ("1", "2")
        r = {
            "passes": dict.fromkeys(prices, True),
            "laws": {
                "---": {p: {"both": {"hits": 2}, "local": {"hits": 1}} for p in prices}
            },
            "comparisons": {
                p: {i: {"min_leave": 1} for i in range(30)} for p in prices
            },
        }
        self.assertTrue(m.verified(r))
        r["comparisons"]["2"][29]["min_leave"] = 0
        self.assertFalse(m.verified(r))
        r["comparisons"]["2"][29]["min_leave"] = 1
        r["laws"]["---"]["1"]["local"]["hits"] = 2
        self.assertFalse(m.verified(r))
