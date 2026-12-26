"""SWIVEL hand cases, using at most two backgrounds."""

import unittest

from rtm_repair_memodaydory_swivel_grade import grade

RIGHT = [[0, 0, 1, 1], [0, 1, 0, 1], [0, 1, 1, 0], [0, 0, 0, 1]]
WRONG = [[1 - b for b in row] for row in RIGHT]
ZERO = [[0] * 4 for _ in range(4)]


class SwivelGradeTest(unittest.TestCase):
    def test_shifted_predictions_can_match_every_transition(self):
        report = grade({"internal": [WRONG], "direct": [RIGHT]}, [1, 6])
        self.assertEqual(report["questions"], 16)
        self.assertEqual(report["quartets"], 4)
        good = report["arms"]["direct"]
        bad = report["arms"]["internal"]
        self.assertEqual(
            (good["hits"], good["perfect"], good["bothCorrect"]), (16, 4, 16)
        )
        self.assertEqual((bad["hits"], bad["perfect"], bad["bothCorrect"]), (0, 0, 0))
        for axis in ("A", "B"):
            for kind, n in (("flip", 5), ("hold", 3)):
                self.assertEqual(
                    bad["transitions"][axis][kind],
                    {"pairs": n, "matched": n, "bothCorrect": 0},
                )

    def test_constant_and_axis_specific(self):
        report = grade({"internal": [ZERO], "onlyA": [[RIGHT[0]] * 4]}, [1, 6])
        flat = report["arms"]["internal"]
        self.assertEqual((flat["hits"], flat["constant"]), (9, 4))
        self.assertEqual(
            flat["byMode"]["AND"], {"hits": 3, "constant": 1, "perfect": 0}
        )
        edges = report["arms"]["onlyA"]["transitions"]
        self.assertEqual(edges["A"]["flip"]["matched"], 5)
        self.assertEqual(edges["B"]["flip"]["matched"], 0)
        self.assertEqual(edges["A"]["hold"]["matched"], 0)
        self.assertEqual(edges["B"]["hold"]["matched"], 3)

    def test_exclude_whole_background(self):
        report = grade({"internal": [RIGHT, WRONG], "other": [ZERO, RIGHT]}, [1, 6])
        diff = report["comparisons"]["other"]
        self.assertEqual((diff["fixed"], diff["lost"], diff["delta"]), (7, 16, -9))
        self.assertEqual(diff["worstLeaveOneOut"], -16)
        self.assertEqual(diff["perfectDelta"], 0)
        # Zero is jointly right on one A edge, one B edge, zero XOR and two AND.
        self.assertEqual(diff["bothCorrectDelta"], -4)

    def test_pooled_noise(self):
        report = grade({"internal": [RIGHT], "reversed": [WRONG]}, [1, 6])
        self.assertEqual(report["backgrounds"], 1)
        self.assertEqual(report["noiseDenominator"], 2048)
        policy = report["arms"]["internal"]["noise"]
        self.assertEqual(
            policy["pre"], {"hits": 1600, "calls": 0, "fixed": 0, "lost": 0}
        )
        self.assertEqual(
            policy["always"], {"hits": 1536, "calls": 2048, "fixed": 336, "lost": 400}
        )
        self.assertEqual(
            policy["select"], {"hits": 1728, "calls": 1024, "fixed": 288, "lost": 160}
        )
        self.assertEqual(
            report["arms"]["reversed"]["noise"]["select"],
            {"hits": 320, "calls": 1024, "fixed": 160, "lost": 288},
        )

    def test_choice_uses_estimates_not_truth(self):
        reversed_est = grade({"internal": [RIGHT]}, [6, 1])["arms"]["internal"]["noise"]
        self.assertEqual(
            reversed_est["select"],
            {"hits": 1408, "calls": 1024, "fixed": 48, "lost": 240},
        )
        tie = grade({"internal": [RIGHT]}, [4, 4])["arms"]["internal"]["noise"]
        self.assertEqual(tie["pre"], tie["select"])

    def test_invalid(self):
        for predictions in (
            {"internal": []},
            {"internal": [RIGHT], "other": []},
            {"internal": [[[2] * 4] * 4]},
        ):
            with self.assertRaises(ValueError):
                grade(predictions, [1, 6])
        with self.assertRaises(ValueError):
            grade({"internal": [RIGHT]}, [1, 17])
