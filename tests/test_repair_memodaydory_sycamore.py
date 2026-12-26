import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_sycamore as s


class Sycamore(unittest.TestCase):
    def test_branch(self):
        z = s.f.ROOTS[1]
        d = {z: (1, 0), s.f.observe(z, 0, -1): (0, 1), s.f.observe(z, 0, 1): (0, 2)}
        self.assertEqual(s.tree(d, z), "412....")
        self.assertEqual(s.tree(d, z, ()), "0......")

    def test_stop(self):
        states = s.f.marginalize([[1] * 128 for _ in range(8)])
        r = s.empirical(states, F(1, 2), True)
        self.assertTrue(all(v == ["3......"] * 8 for v in r.values()))

    def test_exact(self):
        stack = s.a.t.make(1744499)
        p = s.e.parameters(1744499)
        for k in ("q", "v"):
            a = s.compile_net(stack, p, k, [0, 0.5, 1])
            b = s.compile_net(stack, p, k + "_exact", [0, 0.5, 1])
            self.assertEqual(a[0], b[0])
            self.assertLess(float((a[1] - b[1]).abs().max()), 1e-10)

    def test_override(self):
        stack = s.a.t.make(1744498)
        p = s.e.parameters(1744498)
        for k in ("v_off", "v_neutral"):
            v = s.compile_net(stack, p, k, [0, 1])[0]
            self.assertEqual(v[0], v[1])
