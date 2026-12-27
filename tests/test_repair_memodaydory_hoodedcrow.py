import unittest

import rtm_repair_memodaydory_hoodedcrow as t


class Reference(unittest.TestCase):
    def test_mass(self):
        self.assertEqual(sum(x + y for x, y in t.evidence(3)), 1)
        self.assertEqual(len(list(t.worlds(t.L))), 40)

    def test_bits(self):
        for a, b, c in t.worlds(t.Q(1)):
            self.assertEqual(a > t.Q(1, 2), bool(c))
            self.assertEqual(b > t.Q(1, 2), bool(c))
