import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_memodaydory_amberbankpipit as m


class Timing(unittest.TestCase):
    def test_groups(self):
        t = [i for s in m.SEEDS for i in m.order(s)]
        self.assertEqual([t.count(k) for k in range(12)], [2] * 12)
        self.assertTrue(all(len(set(a)) == 3 for a in m.paths299()))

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

    def test_dense(self):
        x = np.linspace(0.6, 1.6, 560).reshape(16, 35)
        p = np.eye(35)[1]
        r = np.arange(16) % 4
        for i in (0, 1, 2):
            x[0, :i] = 0
            a = m.candidate.common.previous.previous.excluded_product(x)
            evidence = a, p, r
            for rule in ([0] * 4, [1] * 4, [2] * 4, [0, 1, 1, 2]):
                c = np.empty(16)
                u, _, levels = m.candidate.symmetric(
                    evidence, x, rule, c, method="products"
                )
                v = m.all_rows(evidence, x, rule)
                np.testing.assert_allclose(u, v, atol=1.0e-13, rtol=0.0)
                np.testing.assert_allclose(
                    m.constant(evidence, x, rule)[0],
                    m.candidate.dissonance(evidence, x, rule, policy="flat")[0],
                    atol=1.0e-13,
                    rtol=0.0,
                )
                np.testing.assert_array_equal(c, 0.5 * levels)
                np.testing.assert_allclose(
                    u, m.reduced(evidence, x, rule), atol=1.0e-13, rtol=0.0
                )

    def test_guard(self):
        x = np.ones((16, 35))
        x[0] = 0.0
        t = (np.ones_like(x), np.full(35, 1.0 / 35), np.arange(16) % 4)
        with self.assertRaises(ValueError):
            m.all_rows(t, x, [2] * 4)

    def test_training_api(self):
        self.assertTrue(callable(m.engine.run.learn_switch))
        self.assertTrue(callable(m.engine.run.attach))
        self.assertIs(m.candidate.train, m.engine.run.train)
