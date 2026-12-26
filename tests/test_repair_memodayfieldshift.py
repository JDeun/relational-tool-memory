"""Synthetic checks for the R9274–76 two-field observation budget and adoption gates."""

import unittest
from unittest.mock import Mock

import numpy as np
import rtm_repair_memodayfieldshift_measure as m
import rtm_repair_memodayfieldshift_score as s
import rtm_repair_memodayfieldshift_verify as audit

eq = np.testing.assert_array_equal
close = np.testing.assert_allclose


class FieldShiftTest(unittest.TestCase):
    def setUp(self):
        self.counts = np.tile([[1, 7], [7, 1], [1, 1], [4, 4]], (4, 1))
        self.tie = np.array(
            [7, 10, 15, 13, 5, 3, 11, 9, 12, 2, 8, 4, 14, 0, 6, 1], np.int8
        )
        self.first = np.tile([0, 0, 1, 1], 4).astype(np.uint8)
        self.guess = np.tile([0, 1, 0, 0], 4).astype(np.uint8)
        self.choices = (
            [7, 10, 15, 13],
            [7, 10, 15, 3],
            [7, 15, 3, 11],
            [7, 15, 10, 13],
        )

    def test_counts_require_binary_history_and_eight_observations_per_condition(self):
        train = np.empty((16, 16, 2), np.uint8)
        for bit in (0, 1):
            train[bit::2, :, 0] = bit
            train[bit::2, :, 1] = np.arange(8)[:, None] < self.counts[:, bit]
        eq(m.learn(train[::-1]), self.counts)
        unbalanced = train.copy()
        unbalanced[0, 3, 0] = 1
        nonbinary = train.copy()
        nonbinary[5, 7, 1] = 2
        for bad in (train[:-1], unbalanced, nonbinary):
            with self.assertRaises(ValueError):
                m.learn(bad)

    def test_policies_share_tie_order_and_keep_past_at_half(self):
        for arm, expected in enumerate(self.choices):
            selected, prediction = m.choose(self.counts, self.first, self.tie, arm)
            eq(selected, expected)
            eq(prediction, self.guess)
        # Even when every site ties, the mixed policy must exclude its first two.
        for arm in (2, 3):
            selected, prediction = m.choose(
                np.full((16, 2), 4), self.first, self.tie, arm
            )
            eq(selected, self.tie[:4])
            eq(prediction, 0)

    def test_first_reply_changes_both_predictions_and_probe_priorities(self):
        counts = np.tile([[1, 4], [7, 1], [4, 7], [1, 1]], (4, 1))
        for bit, expected, guess in (
            (0, [10, 2, 14, 6], [0, 1, 0, 0]),
            (1, [12, 8, 4, 0], [0, 0, 1, 0]),
        ):
            sites, prediction = m.choose(counts, np.full(16, bit), self.tie, 2)
            eq(sites, expected)
            eq(prediction, np.tile(guess, 4))

    def test_exact_two_queries_and_only_probed_second_fields_corrected(self):
        past = np.tile([0, 1, 1, 0], 4).astype(np.uint8)
        second = self.guess ^ 1
        replies = np.column_stack((self.first, second)) ^ past[:, None]
        for arm, expected in enumerate(self.choices):
            with self.subTest(arm=arm):
                db = Mock()
                db.observe.side_effect = lambda ids, fresh: replies.ravel()[
                    ids
                ].tolist()
                sites, bits, decision, calls = m.execute(
                    db, past, self.counts, self.tie, arm
                )
                self.assertEqual(calls, 2)
                self.assertEqual(db.observe.call_count, 2)
                first_call, second_call = db.observe.call_args_list
                eq(first_call.args[0], np.arange(0, 32, 2))
                eq(second_call.args[0], 2 * np.asarray(expected) + 1)
                self.assertEqual(first_call.kwargs, {"fresh": True})
                self.assertEqual(second_call.kwargs, {"fresh": True})
                eq(sites, expected)
                eq(bits, np.concatenate([self.first, second[expected]]))
                result = self.guess.copy()
                result[expected] = second[expected]
                eq(decision, result)


class FieldShiftScoreTest(unittest.TestCase):
    def setUp(self):
        shape = (64, 3, 64)
        decision = np.zeros((*shape, 8, 16), np.uint8)
        decision[..., :4, :8] = 1
        decision[..., 7, :] = 1
        # All histories have an identical +0.5, -0.25, -0.25 uncertainty gain.
        decision[:, 0, :32, 2, 8] = 1
        decision[:, 1:, :16, 2, 7] = 0
        wall = np.full((*shape, 4), 8000, np.int64)
        wall[:, 0, :, 2] = 10000
        self.raw = {
            "decision": decision,
            "change": np.ones((*shape, 16, 2), np.uint8),
            "calls": np.full((*shape, 4), 2, np.int8),
            "cpu": np.full((*shape, 4), 6000, np.int64),
            "wall": wall,
        }

    def test_inclusive_gain_transfer_and_time_boundaries(self):
        score = s.grade(self.raw)
        self.assertTrue(score["adopt"])
        self.assertTrue(score["candidate"])
        close(score["gain"][:, 1], [0.5, -0.25, -0.25])
        close(score["ci"][:, 1], [[0.5, 0.5], [-0.25, -0.25], [-0.25, -0.25]])
        close(score["hits"][:, 7], 16)
        close(score["wallUs"][0], [8, 8, 10, 8])
        close(score["p95Us"][0], [8, 8, 10, 8])
        close(score["cpuUs"], 6)
        totals = self.raw["decision"].sum((2, 4), dtype=np.int64)
        for key, value in audit._summary(self.raw, totals).items():
            eq(score[key], value)

    def test_one_extra_loss_or_nanosecond_changes_the_applicable_gate(self):
        for regime in range(3):
            key = (0, regime, 63, 2, 7)
            self.raw["decision"][key] = 0
            score = s.grade(self.raw)
            self.assertEqual(bool(score["adopt"]), regime != 0)
            self.assertFalse(score["candidate"])
            self.raw["decision"][key] = 1
        self.raw["wall"][0, 0, 0, 2] += 1
        score = s.grade(self.raw)
        self.assertFalse(score["adopt"])
        self.assertFalse(score["candidate"])

    def test_paired_history_interval_can_reject_a_positive_mean(self):
        decision = self.raw["decision"]
        decision[:, 0, :, 2] = 0
        decision[:32, 0, :, 2, :13] = 1
        decision[32:, 0, :, 2, :4] = 1
        score = s.grade(self.raw)
        close(score["gain"][0, 1], 0.5)
        self.assertLess(score["ci"][0, 1, 0], 0)
        self.assertFalse(score["adopt"])
        self.assertFalse(score["candidate"])

    def test_mismatched_sql_budget_and_invalid_clocks(self):
        for field in ("calls", "wall", "cpu"):
            with self.subTest(field=field):
                broken = self.raw[field].copy()
                broken[-1, 2, -1, 3] = 3 if field == "calls" else 0
                with self.assertRaises(ValueError):
                    s.grade(self.raw | {field: broken})
