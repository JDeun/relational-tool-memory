import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_starlight as s


class StarlightTest(unittest.TestCase):
    def test_copies(self):
        for r in (Q(0), Q(1, 2)):
            self.assertEqual(s.copies(r), (Q(1, 2), 0, 0, Q(1, 2)))

    def test_audit(self):
        self.assertEqual(s.posterior(0, False), Q(1, 4))
        self.assertEqual(s.posterior(1, False), Q(1, 6))
        self.assertEqual(s.posterior(2, False), Q(1, 10))
        self.assertEqual(s.posterior(2, True), Q(1, 2))
        with self.assertRaises(ValueError):
            s.posterior(0, True)

    def test_recovery(self):
        self.assertEqual(s.threshold(1, Q(1, 256)), {"recover": 2, "profit": 3})
        self.assertEqual(s.threshold(1, Q(3, 512)), {"recover": 2, "profit": 2})
        self.assertIsNone(s.threshold(4, Q(-1, 100))["recover"])

    def test_single_row(self):
        # Both signs are balanced. The second moment here is signed mass.
        pair = ((1, -1), (1, 1))
        out = s.evaluate([pair], 2, Q(0))
        self.assertEqual(out["clean"]["net"], Q(63, 64))
        self.assertEqual(out["shared"]["net"], Q(31, 64))
        blind = s.evaluate([pair], 2, Q(1, 2))
        self.assertEqual(blind["clean"]["verification"], 0)
