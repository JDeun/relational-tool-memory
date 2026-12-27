import unittest

import rtm_repair_memodaydory_redhead_policy as r


class Policy(unittest.TestCase):
    def test_weak_error(self):
        parts = (0, 1, 0, 1)
        law = (5 / 16, 11 / 16)
        q = 5 / 14
        self.assertEqual(r.inspection(parts, q, law, "nominal", (1 / 16, 1 / 16)), 1)
        self.assertEqual(r.inspection(parts, q, law, "internal", (1 / 16, 1 / 16)), 0)
        self.assertEqual(
            r.inspection(parts, 0.5, (10 / 16, 6 / 16), "internal", (1 / 16, 1 / 16)), 1
        )

    def test_decoder(self):
        self.assertEqual(r.fixed_map_value((0, 1, 0, 1), 0.25, [1, 0], (1, 0)), 63 / 64)
        self.assertEqual(r.fixed_map_value((0, 1, 0, 1), 0.25, [1, 0], (0, 1)), -1 / 64)

    def test_tie_and_override(self):
        plans = {"internal": ["native"] * 9, "direct": ["l2"] * 9}
        self.assertEqual(r.choose("direct", 1, plans), "l2")
        self.assertEqual(r.choose("internal", -1, plans), "emb")
        self.assertEqual(r.choose("removed", 3, plans), "removed")
        self.assertEqual(r.choose("opposite", 2, plans), "opposite")
        self.assertEqual(r.winner({k: 0 for k in r.CHOICES}, r.CHOICES), "emb")
        self.assertEqual(
            r.winner(
                {k: int(k in ("l4", "l2", "native")) for k in r.CHOICES}, r.CHOICES
            ),
            "l2",
        )

    def test_grouped_training(self):
        fields = [0.5, 0.5, 0, 1]
        values = {k: fields for k in r.DIRECT}
        values["output"] = [fields, fields]
        perfect = [1, 1, 1, 1]
        values["native"] = [perfect, perfect]
        ctx = r.g.Context(0.5, (0.25, 0.75), (0.25, 0.75), 0)
        plans, stats = r.train([(values, [1, 1, 0, 1], ctx, 12)], (0.0625, 0.0625))
        self.assertIn("native", plans["internal"])
        self.assertTrue(all(k == "emb" for k in plans["direct"]))
        self.assertAlmostEqual(sum(stats["mass"]), 1)
        self.assertAlmostEqual(sum(stats["rows"]), 12)
        table, _, _ = r.compile_one(values, ctx, "internal", plans, (0.0, 0.0))
        self.assertTrue(all(1 in row for row in table["bits"]))
