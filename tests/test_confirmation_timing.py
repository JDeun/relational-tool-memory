import unittest

import rtm_carry_online_budget_confirmation_timing as m


class Deadline(unittest.TestCase):
    def test_partial_batch(self):
        self.assertEqual(m.completed(300, [75000000, 75000000]), [256, 300, 300])
        self.assertEqual(m.completed(256, [128000001]), [0, 0, 256])

    def test_validation(self):
        for sample in ([0], [-1], [0.01], [], [1, 2]):
            with self.assertRaises(ValueError):
                m.completed(128, sample)

    def test_equal_rows(self):
        runs = [
            {"kind": k, "ns": [250000000], "completed": [0, 0, 256], "maxError": 0.0}
            for k in m.KINDS
        ]
        result = m.summarize([{"rows": 256, "reads": runs}] * 20)
        self.assertEqual(result["internal"]["missedPanels"], [20, 20, 0])
        self.assertEqual(result["linearized"]["ratio"], [0, 0, 1])
        with self.assertRaises(ValueError):
            m.summarize([])

    def test_schedule(self):
        self.assertEqual(
            list(m.pred.dual.base.NAMES),
            ["internal", "direct", "mixed", "mlp", "linearized", "relationOff"],
        )
        self.assertEqual(m.pred.dual.fit.base.rank.route("relationOff"), "relationOff")
        self.assertEqual(
            m.pred.MODELS[1].output(m.pred.dual.train.SEEDS[0]).name,
            "rtm-autoresearch-4453-routed.npz",
        )
