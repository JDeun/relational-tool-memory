"""Synthetic checks for R9254's contrast, restoration and paired decisions."""

import unittest

import numpy as np
import rtm_repair_memodaycenterwrite_score as s

eq = np.testing.assert_array_equal
FLAGS = ("stable", "useful", "direct", "improved", "candidate")
LABELS = np.tile([[0, 0], [0, 1], [1, 0], [1, 1]], (64, 1, 1))
SIGNS = np.ones((3, 2, 64), dtype=int)
SIGNS[:, 1] *= -1
SIGNS[1, :, :32] *= -1


def align_controls(scores):
    scores[:, 2] = scores[:, 0, ::-1]
    scores[:, 9] = scores[:, 0]


def fixture():
    a, b = (2.0 * LABELS - 1).transpose(2, 0, 1)
    scores = np.broadcast_to(a, (3, 10, 2, 64, 4)).copy()
    scores[:, 0] = np.where(SIGNS[..., None] > 0, a, b)
    align_controls(scores)
    raw = {
        "general": np.zeros((24, 3)),
        "errors": np.zeros((32, 4)),
        "check": np.zeros((2, 2)),
    }
    return scores, raw


def evaluate(scores, raw):
    policy = {"scores": scores, "pred": scores > 0, "direction": SIGNS}
    return s.grade(policy, LABELS, raw)


class CenterWriteTest(unittest.TestCase):
    def test_corruption_keeps_clean_truth_and_repair_restores_it(self):
        out = evaluate(*fixture())
        eq(out["hits"][:, 0], [512, 384, 512])
        eq(out["hits"][:, 1], [384, 384, 384])
        eq(out["hits"][:, 2], [256, 384, 256])
        eq(out["agree"][:, 0], [256] * 3)
        eq(out["conflict"][:, 0], [256, 128, 256])
        eq(out["both"][:, 0], [128, 64, 128])
        eq(out["different"][:, 0], [128] * 3)
        eq(out["ci"][[0, 1, 2, 9]], [[0, 0], [128, 128], [256, 256], [0, 0]])
        eq(out["pairCI"], [128, 128])
        for flag in FLAGS:
            self.assertTrue(out[flag])

    def test_all_four_direct_controls_require_eight_hits_and_positive_low(self):
        for arm in (3, 4, 6, 7):
            for loss in (7, 8):
                with self.subTest(arm=arm, loss=loss):
                    scores, raw = fixture()
                    scores[:, arm] = scores[:, 0]
                    scores[:, arm, 0, : 2 * loss : 2, 1] *= -1
                    out = evaluate(scores, raw)
                    self.assertGreater(out["ci"][arm, 0], 0)
                    self.assertTrue(out["useful"] and out["improved"])
                    self.assertEqual(out["direct"], loss == 8)
                    self.assertEqual(out["candidate"], loss == 8)
        scores, raw = fixture()
        scores[:, 7] = scores[:, 0]
        scores[:, 7, 0, :2] *= -1
        out = evaluate(scores, raw)
        self.assertEqual(out["hits"][0, 7], 504)
        self.assertEqual(out["ci"][7, 0], 0)
        self.assertFalse(out["direct"])

    def test_paired_gain_uses_rule_draws_shared_with_hit_comparisons(self):
        draws = np.random.default_rng(925401).integers(32, size=(4096, 32))
        for gain in (7, 8):
            scores, raw = fixture()
            # One wrong institution for one English conflict in each of gain rules.
            scores[:, 5] = scores[:, 0]
            scores[:, 5, 0, : 2 * gain : 2, 1] *= -1
            out = evaluate(scores, raw)
            expected = np.quantile((draws < gain).sum(axis=1), [0.025, 0.975])
            eq(out["pairCI"], expected)
            eq(out["ci"][5], expected)
            self.assertTrue(out["direct"] and out["useful"])
            self.assertEqual(out["improved"], gain == 8)
            self.assertEqual(out["candidate"], gain == 8)

        # The same eight lost pairs concentrated in two bilingual rules.
        scores, raw = fixture()
        scores[:, 5] = scores[:, 0]
        scores[:, 5, 0, :4, 1:3] *= -1
        out = evaluate(scores, raw)
        self.assertEqual(out["both"][0, 5], 120)
        self.assertEqual(out["pairCI"][0], 0)
        self.assertFalse(out["improved"])
        self.assertFalse(out["candidate"])

    def test_eight_more_pairs_cannot_cost_a_single_total_hit(self):
        for lost in (8, 9):
            scores, raw = fixture()
            scores[:, 5] = scores[:, 0]
            # Contrast misses both answers on lost pairs. Alone misses one
            # answer on those same pairs and one on each of eight more pairs.
            scores[:, 5, 0, : 2 * (lost + 8) : 2, 1] *= -1
            scores[:, 0, :, : 2 * lost : 2, 1] *= -1
            align_controls(scores)
            out = evaluate(scores, raw)
            self.assertEqual(out["both"][0, 0] - out["both"][0, 5], 8)
            self.assertGreater(out["pairCI"][0], 0)
            self.assertEqual(out["hits"][0, 0] - out["hits"][0, 5], 8 - lost)
            self.assertEqual(out["improved"], lost == 8)
            self.assertEqual(out["candidate"], lost == 8)

    def test_agreement_loss_is_checked_separately_against_off_and_alone(self):
        for control, neutral, gate, other in (
            (1, 5, "useful", "improved"),
            (5, 1, "improved", "useful"),
        ):
            for loss in (4, 5):
                with self.subTest(control=control, loss=loss):
                    scores, raw = fixture()
                    scores[:, 0, 0, :loss, 0] *= -1
                    align_controls(scores)
                    scores[:, neutral, :, :loss, 0] *= -1
                    out = evaluate(scores, raw)
                    self.assertEqual(out["agree"][0, 0], 256 - loss)
                    self.assertTrue(out[other] and out["direct"])
                    self.assertEqual(out[gate], loss == 4)
                    self.assertEqual(out["candidate"], loss == 4)

    def test_both_correct_boundary(self):
        for count in (79, 80):
            scores, raw = fixture()
            rows, cols = np.argwhere(LABELS[..., 0] != LABELS[..., 1])[count:].T
            scores[:, 0, 1, rows, cols] = scores[:, 0, 0, rows, cols]
            align_controls(scores)
            out = evaluate(scores, raw)
            self.assertEqual(out["both"][0, 0], count)
            self.assertTrue(out["direct"] and out["improved"])
            self.assertEqual(out["useful"], count == 80)
            self.assertEqual(out["candidate"], count == 80)

    def test_usefulness_requires_positive_policy_interval(self):
        scores, raw = fixture()
        # Perfect on 20 rules and wrong in both directions on the other 12.
        scores[:, 0, :, :24, 1:3] *= -1
        align_controls(scores)
        scores[:, 3:8] *= -1
        out = evaluate(scores, raw)
        self.assertEqual(out["both"][0, 0], 80)
        self.assertEqual(out["different"][0, 0], 128)
        eq(out["hits"][0, 0] - out["hits"][0, 1:3], [32, 64])
        self.assertTrue((out["ci"][1:3, 0] <= 0).all())
        self.assertTrue(out["improved"] and out["direct"])
        self.assertFalse(out["useful"])
        self.assertFalse(out["candidate"])

    def assert_unstable(self, scores, raw):
        out = evaluate(scores, raw)
        for flag in FLAGS:
            self.assertFalse(out[flag], flag)

    def test_external_equivalence_and_exact_restoration(self):
        scores, raw = fixture()
        scores[1, 0, 0, 0, 0] = 0
        scores[1, 9, 0, 0, 0] = -1e-4
        self.assertTrue(evaluate(scores, raw)["stable"])
        scores[1, 9, 0, 0, 0] = -1.01e-4
        self.assert_unstable(scores, raw)
        scores[1, 9, 0, 0, 0] = 1e-8
        self.assert_unstable(scores, raw)
        scores, raw = fixture()
        scores[2, 3, 1, 63, 3] += 1e-8
        self.assert_unstable(scores, raw)

    def test_diagnostic_tolerances_and_exact_bypass(self):
        scores, raw = fixture()
        raw["errors"][:] = 1e-4
        raw["check"][:, 0] = 1e-4
        raw["general"][:, 1:] = 42
        self.assertTrue(evaluate(scores, raw)["stable"])
        for name, index, value in (
            *(("errors", (31, col), 1.01e-4) for col in range(4)),
            ("errors", (0, 1), np.nan),
            ("check", (1, 0), 1.01e-4),
            ("check", (0, 1), 1e-9),
            ("general", (23, 0), 1e-9),
            ("general", (0, 2), 1),
        ):
            with self.subTest(name=name, index=index):
                scores, raw = fixture()
                raw[name][index] = value
                self.assert_unstable(scores, raw)
        for name in raw:
            scores, raw = fixture()
            raw[name] = raw[name][:-1]
            self.assert_unstable(scores, raw)
