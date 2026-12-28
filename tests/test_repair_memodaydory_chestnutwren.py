import unittest

import rtm_repair_memodaydory_chestnutwren as t


class Mixture(unittest.TestCase):
    def test_identification(self):
        self.assertEqual(t.study()["recovered"], 24)
        p = t.law(1, t.Q(1, 2), t.Q(3, 5), mode="fresh")
        self.assertEqual(t.redraw(p)[2], t.Q(1, 2))
        self.assertIsNone(t.solve(t.law(1, 0, t.Q(1))))
