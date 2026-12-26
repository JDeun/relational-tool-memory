"""Synthetic tests of paired request gains and the signed-action utility bound."""

import unittest
from unittest.mock import call, patch

import numpy as np
import rtm_repair_impulse_decision as decision
import rtm_repair_impulse_score as grade


class ImpulseScore(unittest.TestCase):
    def setUp(self):
        self.choice = np.zeros((2, 12, 48, 2, 2, 16), np.int8)
        self.edge = np.ones((48, 2, 16))
        self.pairs = np.random.default_rng(1).permutation(48).reshape(6, 2, 2, 2)
        self.r = np.full((2, 12, 48), 0.5)

    def test_tie_and_opposite_priority_share_the_same_edge_across_damage(self):
        a, b = self.pairs[1, 1, 1]
        self.r[0, 0, [a, b]] = 0.25
        self.r[1, 0, [a, b]] = 0.5 + 5e-13
        self.choice[0, 0, a, :, 1, 4] = [-1, 1]
        self.edge[a, 1, 4] = -1
        out = grade.grade(self.choice, self.edge, self.pairs, self.r)
        np.testing.assert_array_equal(out["hit"][0, 0, [a, b]], [0, 1])
        np.testing.assert_array_equal(out["hit"][1, 0, [a, b]], 0.5)
        np.testing.assert_allclose(out["path"][0, 0, a, :, 1, 4], [0.8275, 0.4])
        np.testing.assert_array_equal(out["path"][1], 0.61375)

    def test_bad_bounds_shapes_and_pairs(self):
        args = [self.choice, self.edge, self.pairs, self.r]
        for i, invalid in (
            (0, self.choice + 2),
            (1, self.edge * np.nan),
            (1, self.edge + 1e-5),
            (2, np.zeros_like(self.pairs)),
            (3, self.r[:, :, :47]),
            (3, self.r - 1),
        ):
            altered = args.copy()
            altered[i] = invalid
            with self.assertRaises(ValueError):
                grade.grade(*altered)

    def test_prediction_lock_and_control_alignment(self):
        self.choice[:, [2, 4, 7]] = -1
        previous = np.zeros((2, 10, 48, 2, 2, 16), np.int8)
        previous[:, [4, 9, 0]] = -1
        records = [
            {"choice": self.choice, "probability": self.r},
            {"edge": self.edge, "pairs": self.pairs},
            {"choice": previous},
        ]
        pins = {6831: "previous", 6832: "oldScore", 6838: grade.LOCK}
        with (
            patch.object(grade, "PINS", pins),
            patch.object(grade.io, "load", side_effect=records),
        ):
            meta, out = grade.report()
        self.assertEqual(meta["freeze"], grade.LOCK)
        np.testing.assert_allclose(out["path"][:, 7], 0.4)
        previous[0, 9, 0, 0, 1, 0] = 1
        with (
            patch.object(grade, "PINS", pins),
            patch.object(grade.io, "load", side_effect=records),
            self.assertRaises(AssertionError),
        ):
            grade.report()
        with (
            patch.object(grade, "PINS", {6838: "wrong"}),
            patch.object(grade.io, "load") as load,
            self.assertRaises(ValueError),
        ):
            grade.report()
        load.assert_not_called()


class ImpulseDecision(unittest.TestCase):
    def setUp(self):
        self.pairs = np.random.default_rng(23).permutation(48).reshape(6, 2, 2, 2)
        self.path = np.full((2, 12, 48, 2, 2, 16), 0.58)
        self.path[:, [0, 11]] = 0.60
        self.choice = np.full(self.path.shape, -1, dtype=np.int8)
        self.choice[:, [0, 11]] = 1
        self.policy = {
            "choice": self.choice,
            "z": np.ones((2, 48)),
            "approx": np.full((2, 48), 0.75),
        }
        self.score = {
            "path": self.path,
            "pairs": self.pairs,
            "hit": np.full((2, 12, 48), 0.5),
        }

    def test_language_guard_keeps_both_languages_even_at_positive_mean(self):
        # Keep the overall advantage exactly at the 0.01 threshold.
        first, second = self.pairs[:, 0].ravel(), self.pairs[:, 1].ravel()
        self.path[:, 7, first] = 0.605
        self.path[:, 7, second] = 0.575
        out = decision.summarize(self.score, self.policy)
        np.testing.assert_array_equal(out["best"], 7)
        np.testing.assert_allclose(out["advantage"], 0.01)
        np.testing.assert_allclose(out["advantageInterval"], 0.01)
        np.testing.assert_allclose(out["guard"][:, 6, 0], -0.005)
        self.assertTrue(out["screen"])
        self.path[0, 7, first] += 0.0001
        self.path[0, 7, second] -= 0.0001
        self.choice[1, 11, 0, 0, 0, 0] = -1
        fail = decision.summarize(self.score, self.policy)
        np.testing.assert_array_equal(fail["languagePass"], [False, True])
        np.testing.assert_allclose(fail["advantage"], 0.01)
        self.assertFalse(fail["modelPass"].any())

    def test_pairing_and_reselection_on_every_bootstrap_draw(self):
        self.path.fill(0.5)
        for lang in (0, 1):
            for j, (u, v) in enumerate(self.pairs[:, lang].reshape(12, 2)):
                # Opposite-priority requests offset exactly within each pair.
                self.path[:, 4, u] = 0.625
                self.path[:, 4, v] = 0.375
                # Tied controls trade places only if languages draw independently.
                x = 0.625 if (lang + j) % 2 else 0.375
                self.path[:, 1, [u, v]] = x
                self.path[:, 2, [u, v]] = 1 - x
                self.path[:, 5, [u, v]] = 0.625 if lang else 0.375
        result = decision.summarize(self.score, self.policy)
        np.testing.assert_array_equal(result["lead"], 0)
        np.testing.assert_array_equal(result["interval"][..., [4, 5]], 0)
        np.testing.assert_array_equal(
            result["interval"][:, 0], result["interval"][:, 1]
        )
        np.testing.assert_array_equal(result["advantageInterval"][1], 0)
        self.assertTrue((result["advantageInterval"][0] < 0).all())

    def test_sparse_disagreement_and_reward_bound(self):
        self.choice[:, 1] = self.choice[:, 0]
        self.path[:, 1] = self.path[:, 0]
        for i, count in enumerate((30, 31)):
            self.choice[i, 1].flat[:count] = -1
            self.path[i, 1].flat[:count] -= 0.01
        self.path[0, 3] = 0.597
        self.path[1, 3] = 0.5971
        out = decision.summarize(self.score, self.policy)
        np.testing.assert_array_equal(out["disagreement"][:, 1], [30, 31])
        np.testing.assert_allclose(
            out["upper"][:, 1], 0.4275 * np.array([30, 31]) / 3072
        )
        np.testing.assert_array_equal(out["predictions"][:, 0], [False, True])
        np.testing.assert_array_equal(out["predictions"][:, 1:], True)
        np.testing.assert_array_equal(out["offPass"], [True, False])
        np.testing.assert_array_equal(out["directError"], 0.25)
        np.testing.assert_array_equal(out["correct"], 24)
        self.path[0, 1].flat[:30] = 0.6 - 0.4275
        decision.summarize(self.score, self.policy)
        self.path[0, 1].flat[0] -= 1e-6
        with self.assertRaisesRegex(ValueError, "disagreement bound"):
            decision.summarize(self.score, self.policy)

    def test_malformed_grades_and_actions(self):
        for extra in (
            {"pairs": np.zeros_like(self.pairs)},
            {"path": self.path[..., :15]},
            {"path": self.path * np.nan},
            {"path": self.path * 2},
        ):
            with self.assertRaises(ValueError):
                decision.summarize({**self.score, **extra}, self.policy)
        self.choice[0, 0, 0, 0, 0, 0] = 2
        with self.assertRaises(ValueError):
            decision.summarize(self.score, self.policy)

    def test_pinned_verifier_required_before_decision(self):
        audit = {
            "passed": np.asarray(True),
            "restored": np.ones(2, bool),
            "maxCheckError": 0.002,
            "maxBaseError": 0.002,
        }
        pins = {6838: "policy", 6839: "score", 6840: "verification"}
        with (
            patch.object(decision, "PINS", pins),
            patch.object(
                decision.io, "load", side_effect=[audit, self.score, self.policy]
            ) as load,
        ):
            meta, result = decision.report()
        self.assertTrue(result["screen"])
        self.assertEqual(meta["seed"], 683501)
        self.assertEqual(
            load.call_args_list,
            [
                call(decision.src.file(6840, "verify"), "verification"),
                call(decision.src.file(6839, "score"), "score"),
                call(decision.src.file(6838, "policy"), "policy"),
            ],
        )
        for change in (
            {"passed": np.asarray(False)},
            {"restored": np.array([True, False])},
            {"maxCheckError": 0.0021},
            {"maxBaseError": 0.0021},
        ):
            with (
                patch.object(decision, "PINS", pins),
                patch.object(
                    decision.io, "load", return_value={**audit, **change}
                ) as load,
                self.assertRaises(ValueError),
            ):
                decision.report()
            load.assert_called_once()
