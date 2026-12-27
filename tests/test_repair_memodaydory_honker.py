import unittest

import rtm_repair_memodaydory_honker as h


class Scores(unittest.TestCase):
    def test_gate(self):
        p = [h.pair(2, 1), h.pair(0, 0)]
        self.assertEqual(h.merged(p), [12, 0, 12, 6, 0, 0])
        self.assertEqual(h.best([1, 2, 2], [2, 1]), 1)

    def test_flat(self):
        z = h.mass((1, 2, 3), h.Q(1, 8), h.Q(0))
        self.assertEqual(z, (h.Q(1, 512),) * 8)
