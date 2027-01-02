import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_tarpon as m


class CommandChecks(unittest.TestCase):
    def test_shared_result(self):
        state = (0, Q(1))
        self.assertEqual(m.law(state, 1, False), (Q(1, 2), Q(1, 2)))
        self.assertEqual(m.law(state, 2, False), (Q(1, 2), 0, 0, Q(1, 2)))

    def test_meter_sign(self):
        self.assertEqual(m.law((1, Q(1)), 1, True), (Q(1, 8), Q(7, 8), 0, 0))
        self.assertEqual(m.law((2, Q(1)), 1, True), (0, 0, Q(1, 8), Q(7, 8)))

    def test_fixed_sensor_mixture(self):
        rows = [(Q(1), Q()), (Q(), Q(1)), (Q(1, 2), Q(1, 2))]
        labels = [0, 0, 1]
        # A mixed pair of reports is possible only in the last setting.
        self.assertEqual(m.accuracy(rows, labels, 2), (Q(5, 6), Q(5, 6)))
        self.assertEqual(m.ordered_check(rows, labels, 2), m.accuracy(rows, labels, 2))

    def test_aggregate_before_argmax(self):
        self.assertEqual(m.optimal([3, 3, 5], [0, 0, 1]), (6, 5))
        rows = [(1, 0), (1, 0), (1, 0), (0, 1)]
        classes = m.partition(rows, range(4))
        self.assertEqual(m.ceiling(classes, [0, 0, 1, 1]), (Q(3, 4), Q(1, 2)))
