"""Hand calculations for the changed prior, channels and a tiny decision tree."""

import unittest
from itertools import product

import rtm_repair_memodaydory_woodquail as w


class TestWoodquail(unittest.TestCase):
    def test_active_and_absent(self):
        state = w.latent(1, 2, 1, -1, 1, -1)
        self.assertEqual(state, (3, -1, (2, -2, 4, 4, 4, -3, 0, 0, 4, -4)))
        absent = w.latent(3, 1, -1, 1, -1, 0)
        self.assertEqual(absent, (2, -1, (-6, 6, -4, -4, -4, 0, 0, 0, 0, 0)))

    def test_channel(self):
        self.assertEqual(w.likelihood((1, -1, 1), (2, 4, 3)), 10 * 4 * 11)

    def test_selector(self):
        table = {}
        for x, y, z in product((-1, 1), repeat=3):
            target = y if x > 0 else z
            table[x, y, z] = (0, 1) if target > 0 else (1, 0)
        hits, tree = w.witness(table, ("x", "y", "z"), 2)
        self.assertEqual(hits, 8)
        self.assertEqual(tree["read"], "x")
        self.assertEqual(tree["branches"][1]["read"], "y")
        self.assertEqual(tree["branches"][-1]["read"], "z")
