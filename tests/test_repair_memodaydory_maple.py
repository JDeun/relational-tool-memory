import unittest
from itertools import product
from random import Random

import rtm_repair_memodaydory_maple as m

PLAIN = m.Hardware(tuple(range(7)), (1,) * 7)


class Script:
    def __init__(self, *rolls):
        self.rolls = iter(rolls)

    def randrange(self, stop):
        n = next(self.rolls)
        assert 0 <= n < stop
        return n


class Maple(unittest.TestCase):
    def test_source_switch(self):
        def draw(r, froll):
            return m.sample(Script(froll, *([0] * 7)), PLAIN, r, 1, -1)

        self.assertEqual(draw(-1, 3), (-1, -1, 1, 1, -1, -1, -1))
        self.assertEqual(draw(1, 3), (1, -1, -1, 1, -1, -1, 1))
        self.assertEqual(draw(1, 5), (1, 1, 1, 1, -1, -1, 1))

    def test_thresholds(self):
        thresholds = (27, 29, 30, 26, 27, 28, 30)
        for delta, sign in [(-1, 1), (0, -1)]:
            rng = Script(0, *(k + delta for k in thresholds))
            self.assertEqual(m.sample(rng, PLAIN, 1, 1, 1), (sign,) * 7)

    def test_rewiring(self):
        w = m.wiring(1742198)
        self.assertEqual(w, m.wiring(1742198))
        self.assertEqual(sorted(w.order[:3]), [0, 1, 2])
        self.assertEqual(sorted(w.order[3:]), [3, 4, 5, 6])
        a = m.sample(Random(17), PLAIN, -1, 1, 1)
        b = m.sample(Random(17), w, -1, 1, 1)
        self.assertEqual(
            b, tuple(a[k] * s for k, s in zip(w.order, w.signs, strict=True))
        )

    def test_small_calibration(self):
        block = m.calibrate(1742199, 2)
        self.assertEqual(set(block), {"rows", "seed"})
        self.assertEqual(block, m.calibrate(1742199, 2))
        self.assertEqual(
            [tuple(row[:3]) for row in block["rows"]],
            [case for case in product(m.SIGNS, repeat=3) for _ in range(2)],
        )
        self.assertTrue(
            all(len(row) == 10 and set(row) <= set(m.SIGNS) for row in block["rows"])
        )

    def test_invalid_controls(self):
        with self.assertRaises(ValueError):
            m.sample(Random(99), PLAIN, 0, 1, 1)
        with self.assertRaises(ValueError):
            m.calibrate(1742197, 0)
