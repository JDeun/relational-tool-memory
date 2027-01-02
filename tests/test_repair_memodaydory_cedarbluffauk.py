import unittest

import numpy as np
import rtm_repair_memodaydory_cedarbluffauk as f


class Reuse(unittest.TestCase):
    def test_invariant(self):
        rng = np.random.default_rng(267166001)
        prior = rng.normal(size=16)
        st = f.b.start(prior)
        rule = f.c.policy(f.c.INIT + rng.normal(size=(2, 4)))
        for i in range(10):
            ev = rng.uniform(0.01, 0.9, 2)
            p = rule(st, ev, [1])
            q = rule(st, ev / ev.sum(), [1])
            np.testing.assert_allclose(p, q, atol=1e-12, rtol=0)
            a = f.b.advance(st, ev, [1], change=p)
            b = f.b.advance(st, ev / ev.sum(), [1], change=q)
            np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)
            st = a

    def test_heads(self):
        self.assertEqual(len(set(f.d.METHODS)), 8)
        self.assertEqual(len(f.SEEDS), 12)
