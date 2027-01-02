import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_nyala as n


class NyalaTest(unittest.TestCase):
    def test_agreement(self):
        r, b = Q(-1, 4), Q(3, 4)
        for h in n.COPY:
            w = n.numerators(r, b, h)
            self.assertEqual(Q(w[(1,)], 64), Q(13, 32))
            self.assertEqual(Q(w[1, 1] + w[-1, -1], 64**2), h + (1 - h) * Q(25, 32))
            for x in n.SIGNS:
                self.assertEqual(w[x, -1] + w[x, 1], 64 * w[(x,)])

    def test_conditional(self):
        r = Q(3, 4)
        w = n.numerators(r, Q(1, 4), Q(1))
        # Only a positive X is checked. Its copy must be positive.
        paths = list(n.leaves(["X", 0, ["Y", -1, 1]]))
        fee = Q(1, 512)
        row = n.integrate(paths, w, r, fee)
        self.assertEqual(row["fresh"], 1)
        self.assertEqual(row["checks"], Q(19, 32))
        self.assertEqual(row["trust"], Q(19, 32))
        self.assertEqual(row["reverse"], 0)
        self.assertEqual(row["hit"], Q(3, 4) + Q(19, 32) * Q(1, 8))
        self.assertEqual(row["net"], row["hit"] - fee * Q(51, 32))

    def test_fresh(self):
        r = Q(-3, 4)
        w = n.numerators(r, Q(3, 4), Q(1))
        paths = list(n.leaves(["X", ["X", -1, 1], ["X", 1, -1]]))
        row = n.integrate(paths, w, r, Q(0))
        self.assertEqual(row["reverse"], Q(7**2 + 25**2, 32**2))
        self.assertEqual(row["fallback"], 0)
        self.assertEqual(row["fresh"], 2)
        self.assertEqual(row["checks"], 0)

    def test_permanent_fallback(self):
        row = n.integrate(list(n.leaves(0)), {}, Q(1, 4), Q(1, 128))
        self.assertEqual(row["net"], Q(3, 4))
        self.assertEqual(row["fallback"], 1)
        self.assertEqual(row["reads"], 0)

    def test_bad_tree(self):
        too_long = 1
        for _ in range(9):
            too_long = ["X", 0, too_long]
        for plan in (
            True,
            2,
            ["Y", 1, 0],
            ["X", 0, ["Y", 1, ["Y", 1, -1]]],
            ["D", 0, 1],
            too_long,
        ):
            with self.assertRaises(ValueError):
                list(n.leaves(plan))

    def test_drop(self):
        left = {"by_env": [{"net": Q(k, 4)} for k in [1, 2, 3]]}
        right = {"by_env": [{"net": Q(1, 2)}] * 3}
        diff = n.compare(left, right)
        self.assertEqual(diff["mean"], 0)
        self.assertEqual(diff["min_drop"], Q(-1, 8))
        self.assertEqual(diff["losses"], [0])
