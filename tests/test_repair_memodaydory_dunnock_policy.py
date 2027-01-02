import unittest

import rtm_repair_memodaydory_dunnock_policy as r
from rtm_repair_memodaydory_skylark_policy import plan


class Policy(unittest.TestCase):
    def setUp(self):
        self.plan = plan(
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
            a, _ = r.prepare(v, self.plan, "full")
            before = r.compile_one(v, self.ctx, "full", self.plan)[0]
            v["tri"] = v["tri"].copy()
            v["tri"][1 - j] = 1
            b, order = r.prepare(v, self.plan, "full")
            after = r.compile_one(v, self.ctx, "full", self.plan)[0]
            self.assertEqual(order, (j,))
            self.assertEqual(a, b)
            self.assertEqual(before, after)
            self.assertNotEqual(r.prepare(v, self.plan, "internal")[0], a)

    def test_physical_source(self):
        def read(kind):
            return r.decide(
                self.values,
                kind,
                self.plan,
                (0.25, 0.5, 0, 1),
                0.75,
                self.ctx.channel,
                0,
                0,
                1,
            )

        self.assertEqual(read("internal")[1:], (2, [1, 1, 1, 3, 0, 1, 0]))
        self.assertEqual(read("opposite")[1], 1)
        self.assertEqual(read("full")[2][2], 1)
        self.assertEqual(read("offNext")[1], 3)
        self.assertEqual(read("internal")[0], read("offNext")[0])
        self.assertNotEqual(read("internal")[0], read("opposite")[0])

    def test_finish(self):
        v = {
            **self.values,
            "unknown": [False, False, True],
            "isolated": [0.125, 0.375],
            "lin4": [0.5, 0.5, 0.625, 0.875],
        }
        pred, _, used = r.compile_one(v, self.ctx, "full", self.plan)
        self.assertEqual(used[0][1], [0, 0, 0, 0, 0, 0, 5])
        self.assertEqual(pred["action"], [0, 0])

        swapped = r.compile_one(v, self.ctx, "nativeSwap", self.plan)[0]
        self.assertNotEqual(swapped["bits"], pred["bits"])

    def test_certified_equivalence(self):
        for x in (0, 0.25, 0.5, 1):
            for y in (0, 0.5, 1):
                v = {**self.values, "tri": [x, y, 1, 0]}
                p, _, jobs = r.compile_one(v, self.ctx, "finish", self.plan)
                ref, _, _ = r.compile_one(v, self.ctx, "uncut", self.plan)
                self.assertEqual(p["bits"], ref["bits"])
                self.assertEqual(p["action"], ref["action"])
                for pair in jobs:
                    for item in pair:
                        self.assertLessEqual(item[5], item[0])
