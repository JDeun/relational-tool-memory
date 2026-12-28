import unittest

import rtm_repair_memodaydory_pewterjay as m


class Path(unittest.TestCase):
    def test_extreme(self):
        self.assertEqual(m.limits([(m.Q(3, 2), 1)], 8)[8], [1.0, 1.0])
        self.assertEqual(m.limits([(m.Q(1), 1)], 8)[8], [0.0, 0.0])

    def test_never(self):
        self.assertEqual(m.brute([(m.Q(3, 2), 1)], 7), 0)
