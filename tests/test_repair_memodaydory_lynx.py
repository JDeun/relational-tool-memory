import unittest
from fractions import Fraction
from itertools import product

import rtm_repair_memodaydory_lynx as l


class Tiny(unittest.TestCase):
    def test_split_mass(self):
        for i in l.ARMS:
            a, b = (l.step(l.UNIFORM, i, s) for s in (-1, 1))
            self.assertEqual(sum(a), 64)
            self.assertEqual(tuple(x + y for x, y in zip(a, b, strict=True)), (16,) * 8)
            self.assertGreater(min(min(a), min(b)), 0)

    def test_initial(self):
        self.assertEqual(l.reward(l.UNIFORM, "optimal"), 512)
        self.assertEqual(l.reward(l.UNIFORM, "source"), 512)
        self.assertEqual(l.reward(l.UNIFORM, "state"), 128)
        with self.assertRaises(ValueError):
            l.grade(l.schedule((1,)), 0, 0)

    def test_one_step_by_hand(self):
        plans, n = l.plans(16, 1)
        self.assertEqual(n, 5)
        self.assertEqual(plans["optimal"]["tree"], (3, None, None))
        self.assertEqual(plans["source"]["tree"], (2, None, None))
        self.assertEqual(Fraction(plans["optimal"]["net"]), Fraction(83, 128))
        self.assertEqual(Fraction(plans["source"]["net"]), Fraction(63, 128))

    def test_two_steps(self):
        options = [None, *(l.schedule((i,)) for i in range(4))]
        trees = [None, *product(range(4), options, options)]
        for kind in ("optimal", "source", "state"):
            value, _ = l.optimize(kind, 4, 2)
            self.assertEqual(value, max(l.grade(t, 4, 2, kind) for t in trees))

    def test_fixed_enumeration(self):
        tree, n = l.fixed(4, 3)
        self.assertEqual(n, 85)
        ref = max(
            l.grade(l.schedule(seq), 4, 3)
            for length in range(4)
            for seq in product(range(4), repeat=length)
        )
        self.assertEqual(l.grade(tree, 4, 3), ref)
