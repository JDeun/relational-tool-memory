"""Synthetic language-stratified request tests for R6822."""

import unittest
from unittest.mock import call, patch

import numpy as np
import rtm_repair_keymatch_decision as decision


class KeymatchDecision(unittest.TestCase):
    def setUp(self):
        self.path = np.full(decision.SHAPE, 0.5)
        self.choice = np.zeros(decision.SHAPE, dtype=np.int8)
        self.pairs = np.random.default_rng(7).permutation(48).reshape(6, 2, 2, 2)
        self.arm = decision.src.ARMS.index

    def test_shuffled_opposite_labels_language_means_and_disagreement(self):
        internal, restored = self.arm("internal"), self.arm("restored")
        english = self.pairs[:, 0].ravel()
        other = self.pairs[:, 1].ravel()
        self.path[0, internal, english, 0] = 0.75
        self.path[0, internal, other, 1] = 0.375
        self.path[1, self.arm("lexical")] = 0.75
        self.choice[0, internal, 3, 0, 0, :4] = 1
        self.choice[:, restored] = self.choice[:, internal]
        self.choice[0, self.arm("off"), 3, 0, 0, :3] = -1
        self.choice[1, restored, 0, 0, 1, 15] = 1
        out = decision.summarize(self.path, self.choice, self.pairs)
        self.assertEqual(out["rate"].shape, (2, 11))
        self.assertEqual(out["interval"].shape, (2, 2, 11))
        self.assertEqual(out["guardInterval"].shape, (2, 2, 5, 2))
        np.testing.assert_array_equal(out["languageRate"][0, internal], [0.625, 0.4375])
        self.assertEqual(out["rate"][0, internal], 0.53125)
        self.assertEqual(out["lead"][0, self.arm("bad")], 0.03125)
        self.assertEqual(out["best"][1], self.arm("lexical"))
        self.assertEqual(out["advantage"][1], -0.25)
        np.testing.assert_array_equal(out["guard"][0, 0], [0.125, -0.0625])
        np.testing.assert_array_equal(out["disagreement"][:, self.arm("off")], [4, 0])
        self.assertAlmostEqual(out["upper"][0, self.arm("off")], 0.4275 * 4 / 3072)
        np.testing.assert_array_equal(out["restored"], [True, False])

    def test_keep_pairs_intact_and_reselect_best_after_pooling(self):
        # Opposite requests always cancel. Controls alternate by pair and tie
        # across the two languages. Allowing different winners per language
        # would change the observed maximum, which should stay at 0.5.
        for lang in (0, 1):
            for i, (a, b) in enumerate(self.pairs[:, lang].reshape(12, 2)):
                self.path[:, self.arm("off"), a] = 0.25
                self.path[:, self.arm("off"), b] = 0.75
                x = 0.25 if (i + lang) % 2 else 0.75
                self.path[:, self.arm("average"), [a, b]] = x
                self.path[:, self.arm("tangent"), [a, b]] = 1 - x
                self.path[:, self.arm("uniform"), [a, b]] = 0.625 if lang else 0.375
        out = decision.summarize(self.path, self.choice, self.pairs)
        np.testing.assert_array_equal(out["lead"], 0)
        np.testing.assert_array_equal(out["interval"][..., self.arm("off")], 0)
        np.testing.assert_array_equal(out["interval"][..., self.arm("uniform")], 0)
        np.testing.assert_array_equal(out["advantage"], 0)
        # Reselecting each draw makes the best gap nonpositive. A shared
        # multiplicity across languages would force all these differences to zero.
        self.assertTrue((out["advantageInterval"][0] < 0).all())
        np.testing.assert_array_equal(out["advantageInterval"][1], 0)
        np.testing.assert_array_equal(out["interval"][:, 0], out["interval"][:, 1])

    def test_each_requirement_and_forecast_direction(self):
        lead = np.zeros((2, 11))
        lead[:, self.arm("off")] = 0.03
        lead[:, self.arm("neutral")] = 0.01
        lead[:, self.arm("bad")] = [0.02, -0.01]
        adv = np.full(2, 0.01)
        band = np.array([[0.001, 0.002], [0.015, 0.014]])
        guard = np.full((2, 5, 2), -0.005)
        restored = np.ones(2, bool)
        args = [lead, adv, band, guard, restored]
        out = decision.decide(*args)
        self.assertTrue(out["screen"])
        np.testing.assert_array_equal(out["predictions"], [[1, 1, 1], [1, 1, 0]])
        for m in (0, 1):
            for i, idx, v in [
                (0, (m, self.arm("off")), 0.02999),
                (1, m, 0.00999),
                (2, (0, m), 0),
                (4, m, False),
                *((3, (m, r, l), -0.00501) for r, l in np.ndindex(5, 2)),
            ]:
                fail = [a.copy() for a in args]
                fail[i][idx] = v
                result = decision.decide(*fail)
                self.assertFalse(result["screen"])
                self.assertFalse(result["modelPass"][m])
                self.assertTrue(result["modelPass"][1 - m])

    def test_require_verified_score_and_permutation(self):
        pins = {n: str(n) for n in range(6818, 6822)}
        score = {"path": self.path, "choice": self.choice, "pairs": self.pairs}
        with (
            patch.object(decision, "PINS", pins),
            patch.object(
                decision.io, "load", side_effect=[{"passed": True}, score]
            ) as load,
        ):
            meta, out = decision.report()
        self.assertEqual(meta["seed"], 681704)
        self.assertEqual(meta["replicates"], 10_000)
        self.assertFalse(out["screen"])
        self.assertEqual(
            load.call_args_list,
            [
                call(decision.src.file(6821, "verify"), "6821"),
                call(decision.src.file(6820, "score"), "6820"),
            ],
        )
        with (
            patch.object(decision, "PINS", pins),
            patch.object(
                decision.io, "load", return_value={"passed": [True, False]}
            ) as load,
            self.assertRaises(ValueError),
        ):
            decision.report()
        load.assert_called_once()
        with self.assertRaises(ValueError):
            decision.summarize(self.path, self.choice + 2, self.pairs)
        self.pairs.flat[0] = self.pairs.flat[1]
        with self.assertRaises(ValueError):
            decision.summarize(self.path, self.choice, self.pairs)
