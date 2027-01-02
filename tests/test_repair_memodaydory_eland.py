import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_eland as e


class ElandTest(unittest.TestCase):
    def test_independent(self):
        r, b = Q(-1, 4), Q(7, 8)
        w = e.distribution(r, b, Q(0), "nominal")
        self.assertEqual(Q(w["X", 1], 128), Q(25, 64))
        for x in (-1, 1):
            self.assertEqual(w["Z", x, x], w["Y", x, x])
        self.assertEqual(Q(w["Z", 1, 1] + w["Z", -1, -1], 128**2), Q(113, 128))

    def test_copy_changes_only_opposite(self):
        args = Q(7, 8), Q(1, 4), Q(3, 4)
        w = e.distribution(*args, "nominal")
        v = e.distribution(*args, "adjusted")
        for x in e.SIGNS:
            self.assertEqual(w["X", x], v["X", x])
            for y in e.SIGNS:
                self.assertEqual(w["Y", x, y], v["Y", x, y])
                self.assertEqual(v["Z", x, y], v["Y", x, y])
            self.assertEqual(v["Z", x, x] - w["Z", x, x], w["X", x] * 96)

    def test_conditional(self):
        r = Q(7, 8)
        tree = ["X", 0, ["Z", -1, 1]]
        paths = list(e.leaves(tree, "XZ"))
        for law in e.LAWS:
            w = e.distribution(r, Q(1, 4), Q(1), law)
            row = e.replay(paths, w, r, Q(1, 512))
            self.assertEqual(row["opposite"], Q(39, 64))
            self.assertEqual(
                row["trust" if law == "adjusted" else "reverse"], Q(39, 64)
            )
            self.assertEqual(row["fresh"], 1)
            self.assertEqual(row["reads"], Q(103, 64))
            self.assertEqual(row["net"], row["hit"] - Q(103, 64 * 512))

    def test_fallback(self):
        row = e.replay(list(e.leaves(0, "X")), {}, Q(1, 4), Q(1, 512))
        self.assertEqual(row["net"], Q(11, 16))
        self.assertEqual(row["reads"], 0)

    def test_limits(self):
        deep = 0
        for _ in range(9):
            deep = ["X", deep, 1]
        for tree in (["Z", 0, 0], ["X", 0, ["Y", 1, ["Z", 0, 1]]], deep, True, [], 2):
            with self.assertRaises(ValueError):
                list(e.leaves(tree, "XYZ"))
        with self.assertRaises(ValueError):
            list(e.leaves(["X", ["Z", 1, -1], 0], "XY"))

    def test_drop(self):
        a = {"by_env": [{"net": Q(k, 8)} for k in (3, 5, 7)]}
        b = {"by_env": [{"net": Q(5, 8)}] * 3}
        gap = e.compare(a, b)
        self.assertEqual(gap["mean"], 0)
        self.assertEqual(gap["min_drop"], Q(-1, 8))
        self.assertEqual(gap["losses"], [0])
