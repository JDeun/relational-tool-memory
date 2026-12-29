import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_memodaydory_duskprinia as m


class Timing(unittest.TestCase):
    def test_groups(self):
        t = [i for s in m.SEEDS for i in m.order(s)]
        self.assertEqual([t.count(k) for k in range(12)], [2] * 12)
        self.assertTrue(all(len(set(a)) == 3 for a in m.paths294()))

    def test_order(self):
        self.assertEqual(len(set(m.ARMS)), 20)
        for i in range(3):
            for j in range(2):
                self.assertEqual(set(m.modes(i, j)), set(m.ARMS))

    def test_suffix(self):
        self.assertEqual(
            [k.replace("_keep", "_rebuild") for k in m.ARMS[:10]], list(m.ARMS[10:])
        )
        self.assertIs(m.candidate.base, m.engine.base)

    def test_seed(self):
        used = set()
        for s in m.SEEDS:
            for base in (11000, 71000):
                a = {s + base + 100 * (s % 1000 - 1) + idx for idx in m.order(s)}
                self.assertTrue(used.isdisjoint(a))
                self.assertTrue(all(base <= k - s < base + 300 for k in a))
                used.update(a)
        self.assertEqual(len(used), 48)
        self.assertEqual(
            m.ARMS[:4], ("memory_keep", "external_keep", "standard_keep", "ee_keep")
        )

    def test_parity(self):
        self.assertIs(m.candidate.anchor, m.engine.run.anchor)
        self.assertIs(m.learn.train_routes, m.engine.run.fit.train_routes)
        self.assertEqual(m.ARMS[6:8], ("fast_keep", "always_keep"))
        v = SimpleNamespace()
        x = np.ones(4)
        a, b = object(), object()

        def compute(net, k, e, o):
            return e[0] + o

        def run(e=x, o=x, k=b):
            return m.lookup(v, 0, a, k, (e,), o, True, compute)

        first = run()
        self.assertFalse(first.flags.writeable)
        self.assertIs(run(), first)
        self.assertIsNot(run(k=a), first)
        np.testing.assert_array_equal(run(e=x * 2), 3 * x)
        np.testing.assert_array_equal(run(e=x * 2, o=x * 2), 4 * x)
        self.assertEqual(m.cost(v)[:3], [1, 4, 1])

    def test_in_place_reuse(self):
        view = SimpleNamespace(system=[None] * 4 + [None])
        levels = np.ones(16, dtype=int)
        levels[1::2] = 2
        bank = SimpleNamespace(levels=levels)
        a = np.ones((16, 35))
        p = np.full(35, 1.0 / 35)
        p[0] = p[1] * 2
        p[1] = 0.0
        a[:, 0:2] = 0.0
        a[:, 3:] = 0.0
        region = np.zeros(16, dtype=int)
        half = a / a.sum(1, keepdims=True)
        table = np.ones((16, 16))
        m.revise(
            view,
            "external",
            bank,
            ((a, p, region), half, table, [1] * 4, [1] * 4),
            (None, None),
            {},
            None,
            False,
        )
        self.assertEqual(view.partial, [16, 8, 0])

    def test_missing_mass(self):
        a = np.zeros((2, 35))
        a[:, 1:3] = [2, 3]
        p = np.eye(35)[0]
        r = np.zeros(2, dtype=int)
        u = m.candidate.decide((a, p, r), [2] * 4)[0]
        np.testing.assert_array_equal(u, a / 5.0)
        bank = SimpleNamespace(levels=np.array([1, 1]))
        view = SimpleNamespace()
        m.revise(
            view,
            "external",
            bank,
            ((a, p, r), u, np.ones((2, 16)), [1] * 4, [2] * 4),
            (None, None),
            {},
            None,
            False,
        )
        self.assertEqual(view.partial, [2, 2, 0])
