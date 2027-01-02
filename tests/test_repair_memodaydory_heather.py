import unittest

import rtm_repair_memodaydory_heather as h


class TestRules(unittest.TestCase):
    def test_ties(self):
        self.assertEqual(h.choice((0, 1 / 16, 1 / 16)), ("0", "0"))
        self.assertEqual(h.choice((0, -1, 1)), ("2", "0"))

    def test_axis(self):
        self.assertEqual(h.predict((0, 0, -1), [(0, 0, 1), (0, 1, 0)]), ("02", "00"))

    def test_known(self):
        self.assertEqual(h.scores((1, -1, -1), (0.25, 0.25, -0.5)), (0.5, 0.5, -0.5))
