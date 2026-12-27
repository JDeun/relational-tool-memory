import unittest

import rtm_repair_memodaydory_warbler as w


class Probabilities(unittest.TestCase):
    def test_law(self):
        for x in w.b.SIG:
            for y in w.b.SIG:
                self.assertEqual(
                    sum(w.channel(i, j)[x, y] for i in w.b.SIG for j in w.b.SIG), 512
                )
        self.assertEqual(w.rank([[1, 0], [2, 0], [0, 1]]), 2)
