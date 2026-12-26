"""Synthetic checks of the two-question panel and R9272 decision criteria."""

import unittest

import numpy as np
import rtm_repair_memodayfocuspair_data as d
import rtm_repair_memodayfocuspair_score as s
from rtm_repair_memodayfocuspair_policy import combine

eq = np.testing.assert_array_equal
INDEX = d.edges(926702)
LABELS = d.labels(INDEX)
CONFLICT = LABELS[..., 0] != LABELS[..., 1]
SIGNS = np.ones((3, 2, 64), int)
SIGNS[:, 1] *= -1
SIGNS[1, :, :16] *= -1
SIGNS[1, :, 32:48] *= -1
FLAGS = ("stable", "useful", "direct", "focused", "candidate")


def controls(scores):
    scores[:, 2] = scores[:, 0, ::-1]
    # Exchange questions while holding context, language and edge fixed.
    shared = scores[:, 0].reshape(3, 2, 16, 2, 2, 4)
    scores[:, 5] = shared[:, :, :, ::-1].reshape(3, 2, 64, 4)


def fixture():
    a, b = (2.0 * LABELS - 1).transpose(2, 0, 1)
    scores = np.broadcast_to(a, (3, len(d.ARMS), 2, 64, 4)).copy()
    scores[:, 0] = np.where(SIGNS[..., None] > 0, a, b)
    scores[:, 3:5] = scores[:, :1]  # Neither partial write is a direct control.
    controls(scores)

    def diagnostics():
        return {"errors": np.zeros((16, 2)), "check": np.zeros((2, 2))}

    return scores, diagnostics(), diagnostics() | {"general": np.zeros((24, 3))}


def evaluate(scores, train, raw):
    policy = {
        "scores": scores,
        "pred": (scores > 0).astype(np.int8),
        "direction": SIGNS,
    }
    return s.grade(policy, LABELS, train, raw)


class FocusPairTest(unittest.TestCase):
    def test_each_square_edge_changes_exactly_one_fact(self):
        for seed in (926701, 926702):
            index = d.edges(seed)
            labels = d.labels(index)
            eq(index, index[::4].repeat(4, axis=0))
            eq(np.sort(index.reshape(64, 8)), np.tile(np.arange(4).repeat(2), (64, 1)))
            eq(labels[::2], labels[1::2])
            eq(labels[::4], index[::4] < 2)
            eq(labels[2::4], index[2::4] % 2 == 0)
            changed = (labels[..., 0] != labels[..., 1]).reshape(16, 2, 2, 4)
            eq(changed.sum(1), 1)
            eq(changed.sum(-1), 2)

    def test_flatten_reuses_reports_across_questions_only(self):
        rows = np.arange(192).astype(str).reshape(16, 2, 6)
        questions, reports = d.flatten(rows)
        eq(questions.reshape(16, 2, 2), rows[:, :, :2].transpose(0, 2, 1))
        eq(reports.reshape(16, 2, 2, 4)[:, 0], rows[:, :, 2:])
        eq(reports, reports[np.arange(64) ^ 2])
        rows[-1, 1, 5] = rows[0, 0, 2]
        with self.assertRaises(ValueError):
            d.flatten(rows)

    def test_swapping_and_partial_writes_do_not_cross_languages_or_contexts(self):
        left = np.arange(256).reshape(2, 64, 2)
        right = np.empty((3, 2, 64, 2, 2), int)
        right[..., 0] = left
        right[..., 1] = SIGNS[..., None] == [-1, 1]
        bank = {"left": left, "right": right}
        heads = {}
        for name in ("shared", "direct", "post", "concat", "postConcat"):
            width = 2 if name in ("concat", "postConcat") else 1
            heads[name + "_loc"] = np.zeros((2, width))
            heads[name + "_sd"] = np.ones((2, width))
            heads[name + "_w"] = np.ones((2, width))
            heads[name + "_bias"] = np.zeros(2)
        # The base identifies every slot and edge. The offsets identify sources.
        base = np.arange(256).reshape(64, 4, 1)
        panel = {
            "direction": SIGNS,
            "x": np.stack((base + 2, base - 2)),
            "h": np.stack((base + 7, base - 7)),
            "z": np.stack((3 * base + 3, 3 * base - 3)),
            "off": base + 5,
        }
        policy = combine(bank, heads, panel)
        scores = policy["scores"]
        b, sign = base[..., 0], SIGNS[..., None]
        eq(scores[:, 0], b + 7 * sign)
        eq(scores[:, 1], np.broadcast_to(b + 5, scores[:, 1].shape))
        eq(scores[:, 2], b - 7 * sign)
        eq(scores[:, 3], b + 5 + 2 * sign)
        eq(scores[:, 4], b + 5 * sign)
        eq(scores[:, 5], b[np.arange(64) ^ 2] + 7 * sign)
        eq(scores[:, 6], b + 2 * sign)
        eq(scores[:, 7], 3 * b + 3 * sign)
        eq(scores[:, 8], 2 * b + 2 * sign)
        eq(scores[:, 9], 6 * b + 3 * sign)
        eq(policy["pred"], scores > 0)
        right[0, 0, 2, :, 1] ^= 1
        broken = SIGNS.copy()
        broken[0, 0, 2] *= -1
        with self.assertRaises(AssertionError):
            combine(bank, heads, panel | {"direction": broken})

    def test_clean_truth_through_reversal_corruption_and_question_swap(self):
        out = evaluate(*fixture())
        for key in ("hits", "agree", "conflict", "both", "different", "joint"):
            self.assertEqual(out[key].shape, (3, 10))
            self.assertEqual(out[key].dtype, np.int64)
        eq(out["hits"][:, 0], [512, 384, 512])
        eq(out["hits"][:, 1], [384] * 3)
        eq(out["hits"][:, 2], [256, 384, 256])
        eq(out["hits"][:, 5], [256] * 3)
        eq(out["agree"][:, 0], [256] * 3)
        eq(out["conflict"][:, 0], [256, 128, 256])
        eq(out["both"][:, 0], [128, 64, 128])
        eq(out["different"][:, 0], [128] * 3)
        eq(out["joint"][:, 0], [128, 64, 128])
        eq(out["joint"][:, 5], [0] * 3)
        eq(out["ci"][:6], [[0, 0], [128, 128], [256, 256], [0, 0], [0, 0], [256, 256]])
        for flag in FLAGS:
            self.assertTrue(out[flag])

    def test_multiple_misses_cost_one_joint_success_per_language_and_edge(self):
        scores, train, raw = fixture()
        # Two different questions and institutions miss the same English edge.
        scores[:, 0, 0, 0, 0] *= -1
        scores[:, 0, 1, 2, 0] *= -1
        for i, (slot, edge) in enumerate(((1, 0), (0, 1), (4, 0)), start=1):
            scores[:, 0, 0, slot, edge] *= -1
            controls(scores)
            out = evaluate(scores, train, raw)
            self.assertEqual(out["hits"][0, 0], 510 - i)
            self.assertEqual(out["joint"][0, 0], 127 - i)

    def test_joint_threshold_even_when_all_conflicts_are_correct(self):
        for loss in (64, 65):
            scores, train, raw = fixture()
            rows, edges = np.argwhere(~CONFLICT)[:loss].T
            scores[:, 0, 0, rows, edges] *= -1
            scores[:, 1, :, rows, edges] *= -1
            controls(scores)
            out = evaluate(scores, train, raw)
            self.assertEqual(out["both"][0, 0], 128)
            self.assertEqual(out["joint"][0, 0], 128 - loss)
            self.assertTrue(out["useful"] and out["direct"])
            self.assertEqual(out["focused"], loss == 64)
            self.assertEqual(out["candidate"], loss == 64)

    def test_swap_and_four_direct_thresholds_with_context_intervals(self):
        draw = np.random.default_rng(927201).integers(16, size=(4096, 16))
        for arm in (5, 6, 7, 8, 9):
            gate, minimum = ("focused", 24) if arm == 5 else ("direct", 8)
            for loss in (minimum - 1, minimum):
                with self.subTest(arm=arm, loss=loss):
                    scores, train, raw = fixture()
                    scores[:, arm] = scores[:, 0]
                    # Spread misses across all contexts before reusing a context.
                    i = np.arange(loss)
                    scores[:, arm, 0, (i % 16) * 4, i // 16] *= -1
                    out = evaluate(scores, train, raw)
                    misses = np.bincount(i % 16, minlength=16)[draw].sum(1)
                    eq(out["ci"][arm], np.quantile(misses, [0.025, 0.975]))
                    self.assertGreater(out["ci"][arm, 0], 0)
                    self.assertEqual(out[gate], loss == minimum)
                    self.assertEqual(out["candidate"], loss == minimum)
            # Concentrating the same gain within one context leaves a zero low.
            scores, train, raw = fixture()
            scores[:, arm] = scores[:, 0]
            scores[:, arm, :, :4, : minimum // 8] *= -1
            out = evaluate(scores, train, raw)
            self.assertEqual(out["hits"][0, arm], 512 - minimum)
            self.assertEqual(out["ci"][arm, 0], 0)
            self.assertFalse(out[gate])
            self.assertFalse(out["candidate"])

    def test_useful_requires_conflict_pairs_and_preserved_agreements(self):
        for conflict, limit in ((True, 48), (False, 4)):
            for loss in (limit, limit + 1):
                scores, train, raw = fixture()
                rows, edges = np.argwhere(CONFLICT == conflict)[:loss].T
                scores[:, 0, 0, rows, edges] *= -1
                controls(scores)
                out = evaluate(scores, train, raw)
                self.assertTrue(out["focused"] and out["direct"])
                self.assertEqual(out["useful"], loss == limit)
                self.assertEqual(out["candidate"], loss == limit)

    def assert_unstable(self, scores, train, raw):
        out = evaluate(scores, train, raw)
        for flag in FLAGS:
            self.assertFalse(out[flag], flag)

    def test_both_panels_obey_replay_and_untouched_position_limits(self):
        scores, train, raw = fixture()
        for panel in (train, raw):
            panel["errors"][:] = 1e-4
            panel["check"][:, 0] = 1e-4
        raw["general"][:, 1:] = 123
        self.assertTrue(evaluate(scores, train, raw)["stable"])
        for which in (0, 1):
            for key, index, value in (
                ("errors", (0, 0), 1.01e-4),
                ("errors", (15, 1), 1.01e-4),
                ("errors", (1, 0), np.nan),
                ("check", (1, 0), 1.01e-4),
                ("check", (0, 1), 1e-9),
            ):
                with self.subTest(panel=which, key=key, index=index):
                    scores, train, raw = fixture()
                    (train, raw)[which][key][index] = value
                    self.assert_unstable(scores, train, raw)

    def test_general_inputs_and_exact_repair_even_when_predictions_match(self):
        for col in (0, 2):
            scores, train, raw = fixture()
            raw["general"][23, col] = 1e-8
            self.assert_unstable(scores, train, raw)
        for arm in (0, 9):
            scores, train, raw = fixture()
            scores[2, arm, 1, 63, 3] += 1e-8
            eq(scores[0] > 0, scores[2] > 0)
            self.assert_unstable(scores, train, raw)
