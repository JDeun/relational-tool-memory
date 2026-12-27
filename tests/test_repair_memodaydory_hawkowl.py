import unittest

import rtm_repair_memodaydory_hawkowl as h


class Clusters(unittest.TestCase):
    def test_perfect(self):
        self.assertEqual(h.counts(1, 4, "single")[0], h.Q(7, 12))
        self.assertEqual(h.probs(7, 4, "pair"), (16, 0, 112))

    def test_blind(self):
        self.assertEqual(h.counts(5, 2, "pair"), (h.Q(1, 3), h.Q(1, 3)))
