import unittest

import rtm_repair_memodaydory_highlandowl as h


class Mirror(unittest.TestCase):
    def test_copy(self):
        self.assertEqual(h.copy(h.Q(3, 4)), h.Q(4, 7))

    def test_reverse(self):
        r = (1, -1, 1, 1, 1, -1)
        self.assertEqual(h.prob(r, h.A, 2), h.prob(tuple(-x for x in r), h.A, 2))

    def test_margin(self):
        self.assertEqual(h.decision((h.Q(6), h.Q(1), h.Q(1)))[2], (0, -1, -1))
