import unittest

import rtm_repair_memodaydory_skylark_policy as r


class Policy(unittest.TestCase):
    def setUp(self):
        self.plan = r.plan(
            [[0.25, 0.75, 0, 1], [0.75, 0.25, 0, 1]], [[0, 1, 0, 1], [1, 0, 0, 1]]
        )
        self.values = {
            "first": 0,
            "tri": [0.25, 0.25, 0, 1],
            "unknown": [False] * 3,
            "native": [[0, 1, 0, 1], [1, 0, 0, 1]],
            "removed": [[0, 0, 0, 1]] * 2,
        }
        self.ctx = r.g.Context(0.6, (0.125, 0.875), (0.875, 0.125), 0)

    def test_future_hidden(self):
        for j in (0, 1):
            v = {**self.values, "first": j}
            a, _ = r.prepare(v, self.plan, "internal")
            before = r.compile_one(v, self.ctx, "internal", self.plan)[0]
            v["tri"] = v["tri"].copy()
            v["tri"][1 - j] = 1
            b, order = r.prepare(v, self.plan, "internal")
            after = r.compile_one(v, self.ctx, "internal", self.plan)[0]
            self.assertEqual(order, (j,))
            self.assertEqual(a, b)
            self.assertEqual(before, after)
            self.assertNotEqual(r.prepare(v, self.plan, "both")[0], a)

    def test_physical_source(self):
        def read(kind):
            return r.decide(
                self.values,
                kind,
                self.plan,
                (0,),
                (0.25, 0.5, 0, 1),
                0.75,
                self.ctx.channel,
                0,
                0,
            )

        self.assertEqual(read("internal")[1:], (2, [1, 3, 1, 3, 0]))
        self.assertEqual(read("opposite")[1], 1)
        self.assertEqual(read("full")[2][2], 2)
        self.assertEqual(read("offNext")[1], 3)
        self.assertEqual(read("internal")[0], read("offNext")[0])
        self.assertNotEqual(read("internal")[0], read("opposite")[0])

    def test_finish(self):
        v = {
            **self.values,
            "unknown": [False, False, True],
            "lin4": [0.5, 0.5, 0.125, 0.375],
        }
        pred, _, used = r.compile_one(v, self.ctx, "internal", self.plan)
        self.assertEqual(used[0][1], [0, 5, 0, 0, 0])
        self.assertEqual(pred["action"], [0, 0])
