import unittest

import rtm_repair_memodaydory_phact as p


class TestPhact(unittest.TestCase):
    def test_equal(self):
        self.assertEqual(p.posterior(0.5, 0.5, False), p.Q(1, 2))

    def test_tie(self):
        self.assertEqual(p.posterior(1, 1, True), 1)

    def test_weight(self):
        self.assertEqual(p.mixture((1, 3), (4, 0), p.Q(1, 4)), (7, 9))

    def test_mean(self):
        self.assertEqual(p.mean([(1, 2), (3, 0)]), (2, 1))
