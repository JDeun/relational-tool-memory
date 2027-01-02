import unittest

import rtm_repair_memodaydory_greenshank as g


class NoisyEdit(unittest.TestCase):
    def test_uninformative_ties_take_negative(self):
        row = g.evaluate(4, 8, 8, 0, 4, 1)
        arms = row["arms"]
        self.assertFalse(row["checkAfterA"] or row["checkAfterB"])
        for k in g.ARMS:
            self.assertEqual(arms[k]["hits"], 4096)
        self.assertEqual(arms["always"]["value"], 4096 - 128)
        self.assertEqual(arms["strict"]["changes"], 4096)
        self.assertEqual(arms["strict"]["reportB"]["actual"]["fixed"], 64)
        self.assertEqual(arms["strict"]["reportB"]["mistaken"]["lost"], 64)
        self.assertEqual(arms["bayes"]["changes"], 0)

    def test_anticorrelated_edit(self):
        arms = g.evaluate(4, 15, 8, 0, 4, 1)["arms"]
        self.assertEqual(arms["strict"]["hits"], 512)
        self.assertEqual(arms["bayes"]["hits"], 7680)
        self.assertEqual(arms["bayes"]["reportB"]["actual"]["changes"], 0)
        self.assertEqual(arms["bayes"]["changes"], 4096)

    def test_invert_second_signal(self):
        row = g.evaluate(4, 8, 15, 0, 4, 8)
        self.assertTrue(row["checkAfterA"] and row["checkAfterB"])
        selected = row["arms"]["selective"]
        self.assertEqual(selected["checks"], 128)
        self.assertEqual(selected["hits"], 7680)
        self.assertEqual(selected["value"], 6656)

    def test_cost_tie(self):
        row = g.evaluate(4, 6, 4, 0, 4, 8)
        self.assertFalse(row["checkAfterA"] or row["checkAfterB"])
        self.assertEqual(row["arms"]["always"]["value"], 5120)
        self.assertEqual(row["arms"]["selective"]["value"], 5120)

    def test_only_recheck_B(self):
        row = g.evaluate(1, 1, 1, 0, 4, 1)
        self.assertFalse(row["checkAfterA"])
        self.assertTrue(row["checkAfterB"])
        chosen = row["arms"]["selective"]
        self.assertEqual(chosen["checks"], 22)
        self.assertEqual(chosen["changes"], 15 * 60 + 7 * 4)
        self.assertEqual(chosen["reportB"]["actual"]["net"], 59)
        self.assertEqual(chosen["reportB"]["mistaken"]["net"], -5)
        self.assertEqual(
            chosen["value"] - row["arms"]["ignore"]["value"], 15 * 59 - 7 * 5
        )

    def test_weighting_can_reverse_sign(self):
        row = g.evaluate(1, 1, 8, 0, 3, 1)
        total = g.by_arm()
        examples = {}
        g.record_b(total, examples, row, "strict")
        self.assertEqual(row["massB"], {"mistaken": 7, "actual": 15})
        self.assertEqual(total["gain"]["oppositeSign"], 1)
        self.assertEqual(examples["strict_gain"]["equal"], "-1/4")
        self.assertEqual(examples["strict_gain"]["frequency"], "1/44")


if __name__ == "__main__":
    unittest.main()
