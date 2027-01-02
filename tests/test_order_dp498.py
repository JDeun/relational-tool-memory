import unittest

from rtm_order_dp498 import PAIRS, actions, advance, branch, length, plan


def mass(**weights):
    return tuple(weights.get(a + b, 0) for a, b in PAIRS)


class OrderDP(unittest.TestCase):
    def test_interface(self):
        self.assertEqual(
            [actions(x) for x in ("start", "retry", "renamed")], ["RBM", "RB", "KMP"]
        )
        self.assertEqual(branch("start", "M", "C"), ("M!", "retry", True))
        self.assertEqual(branch("start", "M", "D"), ("MRK", "end", True))
        self.assertEqual(branch("retry", "R", "I"), ("R!BMXK", "end", True))
        self.assertEqual(branch("renamed", "K", "S"), ("K", "end", False))
        self.assertEqual(branch("renamed", "K", "D"), ("K!MK", "end", True))
        self.assertEqual(
            [branch("renamed", "P", m)[0] for m in "CDS"], ["PcK", "PdMK", "PsMK"]
        )
        self.assertEqual(
            [length(f) for f in ("R!BMXK", "PcK", "PdMK", "K!MK")], [5, 2, 3, 3]
        )

    def test_exact_cap(self):
        self.assertEqual(plan("start", 0, 4, mass(CC=1)), (96, -4, -4))
        self.assertEqual(plan("start", 0, 6, mass(CC=1)), (96, 94, 95))
        self.assertEqual(plan("start", 0, 6, mass(DD=1)), (94, -6, 94))
        self.assertEqual(plan("start", 0, 8, mass(II=1)), (-8, 92, -8))
        self.assertEqual(plan("renamed", 1, 2, mass(CD=1)), (-2, 98, -2))
        self.assertEqual(plan("renamed", 1, 3, mass(CD=1)), (97, 98, 97))
        self.assertEqual(plan("renamed", 1, 1, mass(CS=1), valid=0), (-13, -1, -1))

    def test_value_of_inspection(self):
        w = mass(CC=1, SS=1)
        self.assertEqual(plan("start", 0, 5, w), (90, -10, 66))
        self.assertEqual(plan("start", 0, 5, w, probe=False), (78, -10, 66))
        w = mass(CI=1, SC=1)
        self.assertEqual(max(plan("start", 0, 7, w)), 187)
        self.assertEqual(max(plan("start", 0, 7, w, probe=False)), 186)

    def test_silent_wrong_not_revealed(self):
        w = mass(CC=1, DD=4, SS=9)
        a, s, v, mask = advance("renamed", 0, "K", "K", w)
        self.assertEqual((a, s, v), ("start", 1, mass(CC=1, SS=9)))
        self.assertTrue(mask & (1 << PAIRS.index(("C", "C"))))
        self.assertFalse(mask & (1 << PAIRS.index(("S", "S"))))
        # One call left after a second R. K's weighted reward is 99-9*13,
        # less than -10 for an unfinished M, despite C's potential reward.
        self.assertEqual(plan("renamed", 1, 1, v, mask), (-18, -10, -10))
        # The first K has already cost 10 + 9*12. Two more calls cost 20.
        self.assertEqual(plan("renamed", 0, 3, v)[0], -138)

    def test_inspection_observable(self):
        w = mass(CS=3, DD=2, SS=2)
        n, s, v, mask = advance("renamed", 0, "P", "PsMK", w)
        self.assertEqual((n, s, v, mask), ("start", 1, mass(SS=2), 65535))
        self.assertEqual(
            advance("renamed", 1, "K", "K!MK", v := mass(DD=1))[:3], ("start", 2, v)
        )
        with self.assertRaises(ValueError):
            advance("renamed", 0, "P", "PsMK", v)

    def test_invalid_rename_and_zero_mass(self):
        with self.assertRaises(ValueError):
            plan("renamed", 0, 4, mass(IC=1))
        with self.assertRaises(ValueError):
            plan("start", 0, 4, mass())
