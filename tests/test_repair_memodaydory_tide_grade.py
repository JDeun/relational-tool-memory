"""Public aggregate arithmetic on synthetic bit strings. No device access."""

import unittest

import rtm_repair_memodaydory_tide_grade as task


class GradeTests(unittest.TestCase):
    def setUp(self):
        self.targets = [0, 1] * 288
        self.seed = task.SEEDS[0]
        self.bits = "0011" * 288
        self.choices = {
            s: {
                arm: ("1" if arm == "fixed" else "0") * 1152 for arm in task.CHOICE_ARMS
            }
            for s in task.SEEDS
        }
        self.predictions = {
            s: {arm: {"bits": self.bits, "defer": "1" * 1152} for arm in task.ARMS}
            for s in task.SEEDS
        }
        self.stats = {
            s: {
                "brier": {
                    arm: 0.095 if arm in ("internal", "restored") else 0.1
                    for arm in task.ARMS
                },
                "restored": True,
                "withdrawn": True,
                "foldError": 1e-10,
            }
            for s in task.SEEDS
        }

    def grade(self):
        return task.grade(self.targets, self.choices, self.predictions, self.stats)

    def test_threshold_and_choices(self):
        self.choices[self.seed]["internal"] = "12" * 576
        report = self.grade()
        self.assertTrue(report["activeImprovement"])
        seed = report["seeds"][self.seed]
        self.assertEqual(seed["stats"], self.stats[self.seed])
        self.assertEqual(seed["choices"]["internal"]["counts"], [0, 576, 576])
        self.assertEqual(seed["choices"]["fixed"]["disagreeInternal"], 576)
        self.assertEqual(seed["scores"]["internal"]["pairedCorrect"], 576)
        self.assertIsNone(seed["scores"]["internal"]["nondeferredErrorRate"])
        self.stats[self.seed]["brier"]["fixed"] = 0.099999
        report = self.grade()
        self.assertFalse(report["activeImprovement"])
        self.assertFalse(report["seeds"][self.seed]["criteria"]["fixedBrier"])
        self.assertTrue(report["seeds"][task.SEEDS[1]]["activeImprovement"])

    def test_restoration_and_private_flags(self):
        self.stats[self.seed]["withdrawn"] = False
        self.predictions[self.seed]["restored"]["defer"] = "0" + "1" * 1151
        report = self.grade()["seeds"][self.seed]
        self.assertFalse(report["activeImprovement"])
        self.assertFalse(report["withdrawn"])
        self.assertFalse(report["restored"])
        self.stats[self.seed]["withdrawn"] = True
        self.stats[self.seed]["brier"]["withdrawn"] = 0.101
        self.assertFalse(self.grade()["seeds"][self.seed]["withdrawn"])

    def test_group_index_and_diagnostic_only(self):
        bits = list(self.bits)
        bits[-1] = "0"  # swap, tool 9, width 7, Korean
        self.predictions[self.seed]["folded"] = {
            "bits": "".join(bits),
            "defer": "1" * 1151 + "0",
        }
        seed = self.grade()["seeds"][self.seed]
        self.assertTrue(seed["activeImprovement"])
        arm = seed["scores"]["folded"]
        self.assertEqual(arm["pairedCorrect"], 575)
        self.assertEqual(arm["languageDisagreements"], 1)
        self.assertEqual(arm["nondeferredErrorRate"], 1.0)
        self.assertEqual(arm["byLanguage"]["en"]["correct"], 576)
        self.assertEqual(arm["byLanguage"]["ko"]["correct"], 575)
        self.assertEqual(arm["byTool"]["9"]["fixedByInternal"], 1)
        self.assertEqual(arm["byMode"]["swap"]["correct"], 287)
        self.assertEqual(arm["byN"]["7"]["nondeferredErrors"], 1)
        self.assertEqual(arm["leaveOneToolOut"]["9"]["correct"], 864)
        self.assertEqual(arm["leaveOneToolOut"]["6"]["correct"], 863)

    def test_loss_prevents_active_improvement(self):
        for arm in ("internal", "restored"):
            self.predictions[self.seed][arm]["bits"] = "1" + self.bits[1:]
        report = self.grade()["seeds"][self.seed]
        self.assertFalse(report["activeImprovement"])
        self.assertTrue(report["restored"])
        self.assertEqual(report["scores"]["before"]["lostByInternal"], 1)
        self.assertFalse(report["criteria"]["fixedAccuracy"])

    def test_brier_bounds_all_four_cells(self):
        # Each repeated block is correct then wrong, with each defer status.
        self.predictions[self.seed]["flat"] = {
            "bits": "0101" * 288,
            "defer": "0011" * 288,
        }
        self.stats[self.seed]["brier"]["flat"] = 0.35
        arm = self.grade()["seeds"][self.seed]["scores"]["flat"]
        self.assertEqual(arm["brierRange"], [14 / 64, 30 / 64])
        for invalid in (0.15, 0.50, float("nan"), float("inf"), True):
            self.stats[self.seed]["brier"]["flat"] = invalid
            with self.assertRaises(ValueError):
                self.grade()

    def test_reject_bad_seals(self):
        for arm, value in (
            ("fixed", "0" * 1152),
            ("zero", "1" * 1152),
            ("direct", "3" * 1152),
            ("flat", "1"),
        ):
            old = self.choices[self.seed][arm]
            self.choices[self.seed][arm] = value
            with self.assertRaises(ValueError):
                self.grade()
            self.choices[self.seed][arm] = old
        self.targets[0] = False
        with self.assertRaises(ValueError):
            self.grade()
        self.targets[0] = 0
        self.predictions[self.seed]["internal"]["bits"] = "1" * 1151
        with self.assertRaises(ValueError):
            self.grade()
