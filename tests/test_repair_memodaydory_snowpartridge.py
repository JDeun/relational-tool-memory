import unittest

import rtm_repair_memodaydory_snowpartridge as s


class Recovery(unittest.TestCase):
    def test_path(self):
        self.assertEqual(sum(p for _, _, p in s.histories(8)), 1)
        r = s.evaluate(s.d.Plan(n=1, budget=0), 1, 1)
        self.assertEqual(
            [r[k] for k in ("correct", "trust", "ignore", "early")],
            ["7/8", "7/8", "3/4", "0"],
        )

    def test_small(self):
        self.assertEqual(s.report(s.d.Plan(n=3))["overall"]["ignore"], "9/4")
