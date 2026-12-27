import unittest

import rtm_repair_memodaydory_stonefinch as t


class Audits(unittest.TestCase):
    def test_swap(self):
        self.assertEqual(t.guess([0.0, 1.0, 0.0, 0.0]), (-1, 1))
        self.assertEqual(t.guess([0.0, 0.0, 1.0, 0.0]), (1, -1))

    def test_law(self):
        for w in t.GRID:
            self.assertAlmostEqual(
                sum(sum(t.state(w, t.TRAIN, y)) for y in t.product(t.SIG, repeat=4)),
                1.0,
            )

    def test_check(self):
        for s in t.HIDDEN:
            for a in t.ACTIONS:
                self.assertIn(t.execute(t.Random(3), s, a, 3, 2), t.SIG)
