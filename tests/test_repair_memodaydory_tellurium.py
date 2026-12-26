import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_tellurium as t


class Tellurium(unittest.TestCase):
    def test_first_sign(self):
        x = t.source(0, 1, "fair", Q())
        self.assertEqual(x[2], Q(169, 400))
        self.assertEqual(x[1], Q(91, 400))
        self.assertEqual(x[1], x[-1])

    def test_copy_preserves_tie(self):
        x = t.source(0, 1, "fixed", Q(1))
        self.assertEqual(x[-2], Q(169, 400))
        self.assertEqual(x[1], Q(182, 400))
        self.assertEqual(x[-1], 0)

    def test_fresh(self):
        x = t.source(2, 1, "fixed", Q())
        self.assertEqual(x[1], Q(32, 125))
        self.assertEqual(x[-1], Q(8, 125))
        self.assertEqual(t.CONFLICT, Q(8, 25))

    def test_random_placement(self):
        self.assertEqual(
            t.source(1, 1, "fair", Q(1, 2)), t.source(1, -1, "fair", Q(1, 2))
        )

    def test_joint_fee(self):
        x = t.evaluate([[1] * 4], [([1], 1)] * 8, Q(3))
        self.assertEqual(x["hit"], Q(1, 2))
        self.assertEqual(x["joint"], Q(1, 8))
        self.assertEqual(x["worst"], 0)
        self.assertEqual(x["net1"], Q(1, 8) - Q(3, 64) - Q(1, 200))
        self.assertEqual(x["net16"], Q(1, 8) - Q(3, 1024) - Q(1, 200))
