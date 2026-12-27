import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_limpet as l


class Reuse(unittest.TestCase):
    def test_abstain(self):
        self.assertEqual(l.utility(Q(1, 2)), Q(3, 4))
        self.assertEqual(l.utility(Q(1, 8)), Q(7, 8))

    def test_law(self):
        self.assertEqual(l.likelihood("B", 1, "B", -1), 0)
        self.assertEqual(l.likelihood("A", 1, "B", -1), Q(2, 3))

    def test_empty(self):
        self.assertEqual(l.suffix((Q(1), Q()), 0, None), 0)

    def test_known_wiring(self):
        state = (Q(1), Q())
        self.assertEqual(l.suffix(state, 1, None), 1 - l.FEE)
        self.assertEqual(l.suffix(state, 1, ("B",)), l.ABSTAIN - l.FEE)

    def test_unscaled(self):
        state = (Q(1, 8), Q(1, 8))
        self.assertEqual(l.suffix(state, 1, ("A",)), (l.ABSTAIN - l.FEE) / 4)

    def test_invalid_schedule(self):
        with self.assertRaises(ValueError):
            l.suffix((Q(1), Q()), 2, ("A",))
