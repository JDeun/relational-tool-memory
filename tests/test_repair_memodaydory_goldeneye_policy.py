import unittest

import rtm_repair_memodaydory_goldeneye_policy as g


class Training(unittest.TestCase):
    def test_information(self):
        ctx = g.Context(0.5, (0.875, 0.125), (0.9375, 0.0625), 0)
        truth = (0, 1, 0, 1)
        for a in range(4):
            self.assertEqual(
                sum(sum(row) for z in range(2) for row in g.masses(truth, ctx, z, a)), 1
            )
        expected = g.permission([({"emb": truth}, truth, ctx)], "emb")
        self.assertAlmostEqual(expected[3], 15 / 16 - 5 / 8 - 1 / 64)
        self.assertEqual(expected[:3], [0.0, 0.0, 0.0])
        opposite = g.permission([({"emb": truth}, (1, 0, 0, 1), ctx)], "emb")
        self.assertLess(opposite[3], 0)

    def test_omit(self):
        c = g.Context(0.5, (1 / 8, 7 / 8), (1 / 16, 15 / 16), 0)
        v = {"emb": (0.0, 1.0, 0.0, 1.0)}
        p, _ = g.compile_one(v, c, "emb", [False] * 4, [True] * 9)
        self.assertEqual(p["action"], [0, 0])
        self.assertEqual(p["bits"], [[0, 0], [1, 1]])
        self.assertEqual(p["route"], [[0, 0], [0, 0]])
        p, _ = g.compile_one(v, c, "emb", [True] * 4, [True] * 9)
        self.assertEqual(p["action"], [1, 1])
        self.assertEqual(p["bits"], [[0, 1], [0, 1]])

    def test_separate(self):
        v = {"emb": (0.5, 0.5, 0.5, 0.5), "native": [(1.0, 0.0, 1.0), (0.0, 0.0, 1.0)]}
        c = g.Context(0.5, (1 / 8, 7 / 8), (1 / 16, 15 / 16), 0)
        base, r = g.compile_one(v, c, "internal", [True] * 4, [True] * 9)
        fold, t = g.compile_one(v, c, "fold", [True] * 4, [True] * 9)
        self.assertEqual(base, fold)
        self.assertEqual(r, t)
        self.assertEqual(base["action"], [0, 0])
        self.assertEqual(base["route"], [[1, 1], [2, 2]])
        self.assertEqual(base["bits"], [[1, 1], [0, 0]])
        self.assertEqual(base["post"], [[0, 0], [0, 0]])
        fix, loss = g.downstream([(v, (1, 0, 0, 1), c)], "internal", [True] * 4)
        self.assertAlmostEqual(fix[0], 5 / 16)
        self.assertAlmostEqual(loss[0], 3 / 16)

    def test_confidence(self):
        self.assertEqual(
            [g.levels(2, q) for q in (0.5, 0.625, 0.75, 0.9375)], [6, 7, 8, -1]
        )
        self.assertEqual(g.levels(1, 0.25), 5)
        self.assertEqual(g.levels(0, 0.0625), -1)
        self.assertEqual(g.partition((0.6, 0.4)), 1)
        self.assertEqual(g.partition((0.9, 0.1)), 3)
