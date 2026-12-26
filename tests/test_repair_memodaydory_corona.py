import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_corona as c


class Checks(unittest.TestCase):
    def test_pooled(self):
        self.assertEqual(c.average({0: [(1, 3)], 1: [(6, 2)]}), [Q(7, 12)])

    def test_weight(self):
        d = c.shifts([Q(4, 10), Q(1, 4)], [Q(8, 10), Q(1, 4)], [(1, 2), (0, 1)])
        self.assertEqual(d["reverse"], 0.75)
        self.assertEqual(d["same_confidence"], 0.25)
        self.assertEqual(d["weaker"], 0.75)

    def test_crossing(self):
        d = c.shifts([Q(1, 8)], [Q(3, 4)], [(1, 1)])
        self.assertEqual(d["reverse"], 1)
        self.assertEqual(d["weaker"], 0)

    def test_support(self):
        self.assertEqual(len(set(c.z.RATES) & set(c.NEW)), 0)
        self.assertEqual(sum(c.NEW), 2)

    def test_leave(self):
        rows = []
        for h in [0, 1]:
            for k in [*c.r.DIMS, "latest", "exact", "six"]:
                x = int(k == ("matrix" if h == 1 else "before"))
                rows.append(
                    {
                        "h": str(h),
                        "method": k,
                        "net": x,
                        "H": x,
                        "accuracy": x,
                        "brier": 1 - x,
                    }
                )
        a = c.leave(rows, [0, 1])
        self.assertEqual(a[0]["trained"], ["before", "matrix"])
        self.assertEqual(a[7]["trained"], ["matrix"])
        self.assertEqual(a[11]["trained"], ["before"])
