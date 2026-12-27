import unittest

import rtm_repair_memodaydory_eider_policy as p
import rtm_repair_memodaydory_eider_worker as w


class Policy(unittest.TestCase):
    def test_uncertain_inspection(self):
        def act(law, kind="internal", end=(0, 1), q=0.5):
            return p.inspection(end, q, law, kind, (0.0625, 0.0625))

        self.assertEqual(act((0.125, 0.875)), 1)
        self.assertEqual(act((0.875, 0.125)), 1)
        self.assertEqual(act((0.875, 0.125), end=(0, 0.24)), 0)
        self.assertEqual(act((0.44, 0.56)), 0)
        self.assertEqual(act((0.44, 0.56), "nominal"), 1)
        self.assertEqual(act((0.45, 0.55), q=0.8), 0)
        self.assertEqual(act((0.5, 0.5), "alwaysS"), 1)
        self.assertEqual(act((0, 1), "stop"), 0)

    def test_early_read(self):
        self.assertEqual(p.read({}, (0.1, 0.3), "end", 0.75), (0.2, 0))
        self.assertEqual(
            p.read({"lex": [None, 1, 0, 1]}, (0, 1), "single", 0.75), (0.875, 0)
        )
        self.assertEqual(p.cell((0, 1), 0.25), 1)
        self.assertEqual(p.cell((1, 1), 0.9), 5)
        self.assertEqual(p.PLANS, w.ROUTES)
        for m, depth in p.DEPTH.items():
            self.assertEqual(w.DEPTH[w.ROUTES.index(p.category(m))], depth)

    def test_disjoint(self):
        plans = {"internal": ["native"] * 6, "direct": ["end"] * 6}
        ctx = p.g.Context(0.75, (0.125, 0.875), (0.125, 0.875), 0)
        v = {
            "lex": [None, None, 0, 1],
            "native": [[0, 0, 0, 1], [1, 1, 0, 1]],
            "removed": [[0, 0, 0, 1]] * 2,
        }

        def run(m):
            return p.compile_one(v, ctx, m, plans, (0, 0))[0]

        self.assertEqual(run("internal"), run("full"))
        self.assertEqual(run("internal"), run("fold"))
        self.assertEqual(run("removed"), run("fullRemoved"))
        self.assertEqual(run("opposite"), run("fullOpposite"))
        self.assertNotEqual(run("opposite")["bits"], run("internal")["bits"])
        self.assertEqual(run("direct")["bits"], [[0, 0], [0, 0]])

    def test_held_out_mass(self):
        v = {k: [0, 1, 0, 1] for k in p.DIRECT}
        for name in ("output", "native"):
            v[name] = [v["lex"]] * 2
        ctx = p.g.Context(0.75, (0.125, 0.875), (0.125, 0.875), 0)
        plans, s = p.train([(v, [0, 1, 0, 1], ctx, 5, (0, 0))])
        self.assertAlmostEqual(sum(s["mass"]), 1.0)
        self.assertEqual(plans["direct"], plans["internal"])
        self.assertNotIn("native", plans["internal"])
