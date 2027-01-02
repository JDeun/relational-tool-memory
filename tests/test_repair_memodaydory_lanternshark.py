import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_lanternshark as m


class SmallChecks(unittest.TestCase):
    def test_single_no_difference(self):
        q = Q(1, 3)
        h = (0, 1, 0, 0)
        self.assertEqual(m.masses(q, 2, h, True), m.direct(q, 2, h))
        neg, pos = m.direct(q, 2, h)
        self.assertEqual(Q(pos, pos + neg), Q(5, 8))

    def test_shared_and_distinct_devices(self):
        q = Q(1, 3)
        a = m.direct(q, 4, (0, 2, 0, 0))
        b = m.direct(q, 4, (0, 1, 0, 1))
        self.assertNotEqual(a, b)
        self.assertEqual(b, m.masses(q, 4, (0, 2, 0, 0), True))

    def test_one_check(self):
        value, tree = m.evaluate(Q(1, 3), 1, Q(1, 10), (1, 1, 1))
        self.assertEqual(tree, [0, "-", "+"])
        self.assertEqual(value.hit, Q(5, 8))
        self.assertEqual(value.brier, Q(15, 64))
        self.assertEqual(value.net, Q(21, 40))

    def test_stopping_tie(self):
        value, tree = m.evaluate(Q(1, 6), 1, Q(1, 4), (1, 3))
        self.assertEqual(tree, "+")
        self.assertEqual(value.calls, 0)
        self.assertEqual(value.brier, Q(1, 4))

    def test_private_device_used_probability(self):
        value, _ = m.evaluate(Q(1, 5), 2, Q(1, 20), (4, 3, 1))
        self.assertEqual(value.used_third, 1)
