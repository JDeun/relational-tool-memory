import unittest

import rtm_repair_memodaydory_riverfalcon as f


class Parity(unittest.TestCase):
    def test_uniform(self):
        self.assertEqual(f.invariant([f.Q(1, 6)] * 6), 1)

    def test_alternating(self):
        for i in range(3):
            for j in range(3):
                self.assertEqual(sum((-1) ** f.odd(p) for p in f.P if p[i] == j), 0)
