import unittest
from itertools import permutations

import numpy as np
import rtm_repair_memodaydory_pineplainfalcon as i


class TestNames(unittest.TestCase):
    def test_exchange(self):
        m = i.d.law(4)
        K = (1 - m.copy) * np.outer(m.src, m.dst) + m.copy * np.diag(m.src)
        # All assignments for the three reachable names have equal multiplicity.
        for n in i.d.SIZE:
            x = i.q.Target(np.zeros(2, int), np.zeros(2, int), np.arange(2), False)
            for rate in (0.0, 0.37, 1.0):
                y = i.anonymous(K, x, n, np.ones(2), np.full((2, 1), rate))
                vals = np.zeros_like(y)
                for triple in permutations(range(n), 3):
                    if 0 not in triple:
                        continue
                    a = triple.index(0)
                    for b in range(2):
                        if b in triple:
                            t = triple.index(b)
                            vals[b, triple[0]] += rate * K[a, t] + (1 - rate) * K[t, a]
                np.testing.assert_allclose(y, i.d.norm(vals), rtol=0, atol=2e-12)

    def test_transfer(self):
        b, m, _ = i.f.train(161756001, 1)
        typ = i.c.fit(161756001)
        for k in i.a.CASES:
            v = i.trial(161756100 + k, k, (typ, b, m), 128)
            if k < 4:
                self.assertEqual(v["conflict"], 0)

    def test_order(self):
        rng = np.random.default_rng(161756201)
        w = i.d.World(rng, 32, 12, i.d.law(4))
        s = i.Schema(rng, w, False)
        np.testing.assert_array_equal(
            np.sort(s.walk(), axis=1), np.tile(np.arange(12), (64, 1))
        )
