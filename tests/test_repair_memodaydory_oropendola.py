import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_oropendola as o


class TestOropendola(unittest.TestCase):
    def test_shared_execution(self):
        self.assertEqual(o.request(1, 1, 3), (28, 12, 12, 12))
        self.assertEqual(o.request(-1, -1, 1), o.request(1, 1, 3))
        self.assertEqual(o.request(1, -1, 2), (12, 20, 20, 12))

    def test_two_requests(self):
        counts = dict(o.histograms(2))
        self.assertEqual(len(counts), 10)
        self.assertEqual(counts[1, 0, 1, 0], 2)
        self.assertEqual(sum(counts.values()), 16)

    def test_only_standards(self):
        # Knowing R in isolation adds no information about the law pair.
        self.assertEqual(o.accuracy(0, 0), Q(3, 4))
        self.assertEqual(o.accuracy(0, 2), Q(3, 4))

    def test_one_request(self):
        # CE=+: always choose ++. CE=-: the product of both observed
        # signs agrees with E with probability (1 + (1/2)^3)/2.
        self.assertEqual(o.accuracy(1, 0), Q(9, 16) + Q(3, 8) * Q(9, 16))
