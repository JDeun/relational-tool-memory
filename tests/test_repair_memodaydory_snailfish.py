import unittest
from fractions import Fraction

import rtm_repair_memodaydory_snailfish as s


def row(d):
    full = {}
    for key in s.CHOICES:
        hits = 64 + (d if key == s.PRIMARY else 0)
        full[key] = {
            "hits": hits,
            "net16": 16 * hits - 56,
            "pair": 20,
            "cost_units": 56,
            "stop": 24,
            "twice": 16,
        }
    return {"full": full, "window": full, "diff": dict.fromkeys(s.CHOICES, 0)}


class Test(unittest.TestCase):
    def test_margin(self):
        out = s.compare([row(1), row(2)])
        self.assertTrue(out["replicated"])
        self.assertEqual(out["extra_calls"], 24)
        self.assertEqual(Fraction(out["signed_margin_per_extra_call"]), Fraction(1, 8))

    def test_robustness(self):
        out = s.compare([row(1), row(0)])
        self.assertFalse(out["replicated"])
        self.assertEqual(out["full"]["joint16"]["hits_loo"], 0)

    def test_negative(self):
        out = s.compare([row(-1), row(0)])
        self.assertFalse(out["strictly_affordable_nonnegative_cost"])
