import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_sandgrouse as s


class Hand(unittest.TestCase):
    def test_zero_budget(self):
        outcome = s.choose(6, 6, 1, limit=0)
        for k in ("fixed", "greedy", "adaptive"):
            self.assertEqual(outcome[k], outcome["none"])
        nets = [
            s.metrics(v, o, 1, 0)["net"]
            for v, o in zip(outcome["none"], outcome["oracle"], strict=True)
        ]
        self.assertEqual(nets, [F(1385, 2048), F(1265, 2048)])

    def test_calibration_fee_is_once_per_block(self):
        row = s.Counts(s.scale(1), s.scale(1), s.scale(1))
        oracle = s.Counts(s.scale(1), 0, 0)
        values = s.metrics(row, oracle, 4, 1)
        self.assertEqual(values["net"], 1 - F(1, 64) - F(1, 256))
        self.assertEqual(values["regret"], F(5, 256))

    def test_single_sample_does_not_change_plan(self):
        # The posterior independent weight after one 11 pair is 3/11,
        # still above the 1/8 threshold for buying on passive B.
        result = s.choose(6, 6, 8192, limit=1)
        self.assertEqual(result["adaptive"], result["none"])
        self.assertEqual(result["greedy"], result["fixed"])

    def test_two_sample_lookahead(self):
        # Only two successive 11 outcomes can turn the question probe off.
        # Their two conditional probabilities are (9/64)^2 and (3/8)^2.
        length = 8192
        result = s.choose(6, 6, length, limit=2)
        self.assertEqual(result["greedy"], result["none"])
        self.assertEqual(result["fixed"][0].audits, 2 * s.scale(2))
        for k, prob in enumerate((F(9, 64), F(3, 8))):
            row = s.metrics(result["adaptive"][k], result["oracle"][k], length, 2)
            self.assertEqual(row["audits"], 1 + prob)
            self.assertEqual(row["paid"], F(15, 32) * (1 - prob**2))
        self.assertGreater(
            s.score(result["adaptive"], (1, 1), length),
            s.score(result["fixed"], (1, 1), length),
        )

    def test_manual_averages(self):
        unit = s.scale(8)
        one = s.Counts(unit, 0, unit)
        two = s.Counts(unit, 0, 2 * unit)
        pair = {name: (one, two) for name in s.ARMS}
        summary = s.aggregate([pair], 2, (0, 1))
        self.assertEqual(summary["policies"]["adaptive"]["audits"], F(3, 2))
        self.assertEqual(summary["policies"]["adaptive"]["net"], 1 - F(3, 256))
        self.assertEqual(summary["adaptiveVs"]["fixed"]["tie"], 1)
