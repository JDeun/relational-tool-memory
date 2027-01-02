import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_pika as p


class CopyPartitions(unittest.TestCase):
    def test_three_source_patterns(self):
        self.assertEqual(p.partitions(3), ("000", "001", "010", "011", "012"))

    def test_parity(self):
        r, b = Q(-1, 3), Q(1, 2)
        self.assertEqual(p.moment("010", (0, 2), r, b), 1)
        self.assertEqual(p.moment("010", (0, 1), r, b), Q(1, 4))
        self.assertEqual(p.moment("010", (0, 1, 2), r, b), Q(-1, 6))
        self.assertEqual(p.moment("012", (0, 1, 2), r, b), Q(-1, 24))

    def test_gap_by_pair(self):
        args = Q(1, 3), Q(1, 2)
        cert = p.certificate("010", *args)
        self.assertEqual(cert["sum"], Q(3, 2))
        self.assertEqual(
            cert["gaps"], {"XYZ/XY": Q(3, 4), "XYZ/XZ": 0, "XYZ/YZ": Q(3, 4)}
        )
        for partition in ("000", "012"):
            self.assertEqual(p.certificate(partition, *args)["sum"], 0)

    def test_shared_and_fresh(self):
        same = p.law("00", 1, Q(1, 2))
        fresh = p.law("01", 1, Q(1, 2))
        self.assertEqual(list(same.values()), [Q(1, 4), 0, 0, Q(3, 4)])
        self.assertEqual(list(fresh.values()), [Q(k, 16) for k in (1, 3, 3, 9)])
        self.assertEqual(p.tv(same, fresh), Q(3, 8))
        self.assertEqual(p.marginal(p.law("010", 1, Q(1, 2)), (0, 2)), same)

    def test_undefined_contrast(self):
        with self.assertRaises(ValueError):
            p.certificate("001", 0, Q(1, 2))
