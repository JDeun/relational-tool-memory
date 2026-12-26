"""Hand checks of signs, switches and balanced joint masses."""

import unittest

import rtm_repair_memodaydory_topmast as tm


class Topmast(unittest.TestCase):
    def test_simple(self):
        self.assertEqual(list(tm.contexts(4)), [(1, 1, 1, 1)])
        choices, clean = tm.decide((1, 1, 1, 1))
        self.assertFalse(clean)
        self.assertEqual(choices["map"], (1, -1))
        self.assertEqual(choices["gated"], (-1, -1))

    def test_switch(self):
        # h=10,f=9, C=6, D=3: stay. Reversing roles of B switches the
        # sign orientation only if the contrast is the dominant component.
        choices, clean = tm.decide((8, 2, 1, 2))
        self.assertTrue(clean)
        self.assertEqual(choices["gated"], (1, 1))
        # h=15,f=9, C=5,D=3 also stays. A larger difference, with
        # a smaller mass, can move a weighted flip back to a hold.
        choices, clean = tm.decide((10, 3, 1, 5))
        self.assertTrue(clean)
        self.assertEqual(choices["weighted"], (1, -1))
        self.assertEqual(choices["gated"], (1, 1))

    def test_joint(self):
        rows = ((4, 1, 1, 7), (5, 2, 4, 8))
        self.assertEqual(tm.tally(rows, ((-1, -1), (-1, 1)))[1:], (11, 4, 7, 19))
        scores, top, _, _ = tm.analyze(rows)
        self.assertEqual(top[0], scores["marginal"][0])
        self.assertEqual(top[-1], scores["map"][-1])
