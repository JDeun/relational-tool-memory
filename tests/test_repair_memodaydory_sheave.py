"""Small checks for SHEAVE."""

import unittest

from rtm_repair_memodaydory_sheave import enumerate_triples, selection, transport


class InformationControl(unittest.TestCase):
    def test_non_self_inverse(self):
        src = (2, 0, 1)
        dst = (1, 2, 0)
        self.assertEqual(transport(src, dst, 0), 2)
        self.assertEqual(transport(src, src, 2), 2)

    def test_triples(self):
        self.assertEqual(enumerate_triples()["matchedTriples"], 6**3 * 3**4)

    def test_direct_control(self):
        r = selection()
        self.assertEqual(sum(r["oneBitHitCounts"].values()), 256)
        self.assertEqual(r["oneBitBest"], 6)
        for key in ("conditionalDirect", "selectBeforeEncoding", "twoBit"):
            self.assertEqual(r[key], 8)
