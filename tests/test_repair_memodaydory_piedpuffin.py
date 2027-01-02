import unittest

import rtm_repair_memodaydory_piedpuffin as p


class Jobs(unittest.TestCase):
    def test_matched(self):
        self.assertEqual(p.measure([(0, True), (0, False)])["accuracy"], p.Q(5, 8))

    def test_parity(self):
        self.assertEqual(len(p.corners(False)), 8)
        self.assertEqual(len(p.corners(True)), 16)
