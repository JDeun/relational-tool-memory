import unittest

import rtm_repair_memodaydory_goldfish as g


class Transfer(unittest.TestCase):
    def test_seeds(self):
        with self.assertRaises(ValueError):
            g.audit([2202801, 2202804])
        self.assertEqual(len(g.audit([2202831])), 1)

    def test_fit(self):
        rows = [((1, 1), (-1, 1))] * 12
        self.assertGreater(g.fit(rows)[2], 0.7)
        self.assertEqual(g.fit(rows), g.fit([((-1, -1), (1, -1))] * 12))
        self.assertEqual(g.fit([]), g.UNIFORM)

    def test_coupling(self):
        p = (0.57, 0.23, 0.13, 0.07)
        d = g.priors(p)["independent"]
        self.assertAlmostEqual(g.fields(d)[2], 0)
        self.assertAlmostEqual(p[0] + p[2], d[0] + d[2])
        self.assertAlmostEqual(p[0] + p[3], d[0] + d[3])
        self.assertEqual(g.audit_fields(p, 1)[0], 5)

    def test_purchases(self):
        p = g.solve(g.UNIFORM, 1, 1)
        self.assertAlmostEqual(p.value, (0.875 + 0.5) / 2 - 1 / 64)
        self.assertEqual(p.probe, 0)
        self.assertEqual(g.act(p, lambda i: (1, -1)), (-1, 1))
        self.assertEqual(g.solve(g.UNIFORM, 32, 3).probe, -1)
        self.assertEqual(
            g.evaluate(p, g.Device((-1, 1), (((1, -1),), ()), -1, -1)), (1, 1)
        )

    def test_discordance(self):
        x = [(0, 1), (1, 2), (1, 0)]
        y = [(1, 1), (0, 2), (0, 0)]
        r = g.grade(x, y, 8)
        self.assertEqual((r["fixed"], r["lost"], r["net64"]), (2, 1, 104))
        d = g.effect([r, g.grade(y, y, 8)], [r, r], "hits")
        self.assertEqual((d["loo_min"], d["loo_max"]), (-1, 0))
