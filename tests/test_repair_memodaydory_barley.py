import unittest
from random import Random

import rtm_repair_memodaydory_barley as b


class TestRaw(unittest.TestCase):
    def test_permanent(self):
        rng = Random(2)
        for _ in range(12):
            t, u = b.latent(rng, 2)
            self.assertEqual(t, u)
        with self.assertRaises(ValueError):
            b.latent(rng, -1)

    def test_two_axes(self):
        rows = b.sample(Random(4), (0, 2), 4)
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(set(row), {"passive", "swap", "fresh"})
            for z in row.values():
                self.assertEqual(len(z), 4)
                self.assertTrue(set(z) <= set("0123"))

    def test_all_choices(self):
        from itertools import product

        class Bits:
            def __init__(self, values):
                self.bits = iter(values)

            def getrandbits(self, n):
                return next(self.bits)

        # T and T' equal, S and S' independent. Enumerate the seven fair coins.
        rows = [b.pair(Bits(t), 2, 0) for t in product((0, 1), repeat=7)]
        self.assertEqual([rows.count(str(i)) for i in range(4)], [40, 24, 24, 40])
