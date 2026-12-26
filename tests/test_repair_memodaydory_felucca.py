"""Hand checks for FELUCCA's policy enumeration and tie handling."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_felucca as f


class FeluccaTests(unittest.TestCase):
    def test_policy_order_and_size(self):
        self.assertEqual(len(f.policies("F")), 10)
        self.assertEqual(len(f.policies("Z")), 10)
        joint = list(f.policies("joint"))
        self.assertEqual(len(joint), 36)
        self.assertEqual(joint[0], "stop 00")
        self.assertEqual(joint[4], "Z 00/00")
        self.assertEqual(joint[-1], "E 11/11")

    def test_strict_f_threshold(self):
        lines = f.policies("F")
        for t in (F(-1, 9), F(1, 9)):
            self.assertEqual(f.winners(lines, t)[0], "stop 0")
        self.assertEqual(f.winners(lines, F(-1, 8)), ["Z 0/1"])
        self.assertEqual(f.winners(lines, F(1, 8)), ["Z 1/0"])

    def test_singleton_and_coincident_lines(self):
        lines = {"stop": (0, 0), "left": (0, -1), "right": (0, 1), "copy": (0, 1)}
        regions = f.envelope(lines)
        self.assertEqual([r["policy"] for r in regions], ["left", "stop", "right"])
        self.assertEqual([r["length"] for r in regions], [1, 0, 1])
        self.assertEqual([f.contains(r, F(0)) for r in regions], [False, True, False])
        self.assertEqual(f.winners(lines, F(1)), ["right", "copy"])

    def test_dominated_intersection_omitted(self):
        lines = {"best": (3, 0), "a": (0, -1), "b": (0, 1)}
        (region,) = f.envelope(lines)
        self.assertEqual(region["length"], 2)
        self.assertTrue(f.contains(region, F(-1)))
        self.assertTrue(f.contains(region, F(1)))


if __name__ == "__main__":
    unittest.main()
