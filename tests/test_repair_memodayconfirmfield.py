"""Synthetic checks for R9280–82 corroboration, coverage and recovery."""

import unittest
from unittest.mock import Mock

import numpy as np
import rtm_repair_memodayconfirmfield_measure as m
import rtm_repair_memodayconfirmfield_score as s
import rtm_repair_memodayconfirmfield_verify as audit

eq = np.testing.assert_array_equal


class ConfirmFieldTest(unittest.TestCase):
    def setUp(self):
        self.freq = np.tile([1, 7, 1, 4], 4)
        self.tie = np.array(
            [7, 10, 15, 13, 5, 3, 11, 9, 12, 2, 8, 4, 14, 0, 6, 1], np.int8
        )
        self.prior = np.zeros(16, np.int8)
        self.sites = np.array([7, 15, 3, 0])

    def test_immediate_correction_then_one_or_two_net_counterexamples(self):
        for arm in (1, 2, 3, 4):
            state = self.prior.copy()
            for reply, expected in zip([1, 0, 1, 1], [1, 0, 1, 2], strict=True):
                previous = state.copy()
                seen = np.array([1, 0, 1, reply], np.uint8)
                chosen, after = m.update(self.freq, self.sites, seen, state, arm)
                eq(chosen[self.sites], seen)
                eq(state, previous)
                eq(after[1:], 0)
                self.assertEqual(after[0], expected)
                # The next probe goes elsewhere. Only accumulated evidence remains.
                other = np.array([7, 15, 3, 11])
                decision, state = m.update(
                    self.freq, other, np.ones(4, np.uint8), after, arm
                )
                self.assertEqual(decision[0], expected >= (1 if arm == 1 else 2))
                self.assertEqual(state[0], expected)

    def test_reversal_tracks_current_condition_and_never_flips_a_tie(self):
        self.prior[:4] = 2
        sites = np.array([4, 5, 6, 7])
        for freq, expected in (
            (self.freq, [1, 0, 1, 0]),
            (8 - self.freq, [0, 1, 0, 0]),
        ):
            changed, state = m.update(freq, sites, np.zeros(4, np.uint8), self.prior, 2)
            eq(changed[:4], expected)
            eq(state[:4], self.prior[:4])
            eq(
                state[sites],
                np.where(freq[sites] == 4, 0, np.where(freq[sites] > 4, 1, -1)),
            )
            fixed, frozen = m.update(freq, sites, np.ones(4, np.uint8), self.prior, 0)
            eq(fixed[:4], freq[:4] > 4)
            eq(fixed[sites], 1)
            eq(frozen, self.prior)

    def test_clip_after_each_reply_and_restore_after_return(self):
        # Three ordinary observations, four reversals, then the original source.
        replies = [0, 0, 0, 1, 1, 1, 1, 0]
        for arm, expected in (
            (2, [-1, -2, -3, -2, -1, 0, 1, 0]),
            (4, [-1, -1, -1, 0, 1, 2, 2, 1]),
        ):
            state = self.prior.copy()
            for reply, level in zip(replies, expected, strict=True):
                seen = np.array([1, 1, 1, reply], np.uint8)
                current, state = m.update(self.freq, self.sites, seen, state, arm)
                self.assertEqual(current[0], reply)
                self.assertEqual(state[0], level)
                unobserved, _ = m.update(
                    self.freq, np.array([7, 15, 3, 11]), seen, state, arm
                )
                self.assertEqual(unobserved[0], level >= 2)

    def test_balanced_fourth_probe_visits_each_confident_site_before_repeating(self):
        visits = np.zeros(16, int)
        eq(m.select(self.freq, self.tie, visits, 0), [7, 15, 3, 11])
        for arm in (1, 2, 4):
            eq(m.select(self.freq, self.tie, visits, arm), [7, 15, 3, 10])
        past = np.tile([1, 1, 0, 0], 4).astype(np.uint8)
        first = np.tile([1, 0, 1, 0], 4).astype(np.uint8)
        second = (self.freq <= 4).astype(np.uint8)
        counts = np.column_stack((self.freq, self.freq))
        answers = (np.column_stack((first, second)) ^ past[:, None]).ravel()
        expected = [10, 13, 5, 9, 12, 2, 8, 4, 14, 0, 6, 1]
        state = self.prior.copy()
        for site in expected + expected[:1]:
            db = Mock()
            db.observe.side_effect = lambda ids, fresh: answers[ids].tolist()
            sites, bits, decision, state, calls = m.execute(
                db, past, counts, state, visits, self.tie, 3
            )
            eq(sites, [7, 15, 3, site])
            eq(bits, np.concatenate([first, second[sites]]))
            eq(decision[sites], second[sites])
            self.assertEqual(calls, 2)
            before, after = db.observe.call_args_list
            eq(before.args[0], np.arange(0, 32, 2))
            eq(after.args[0], 2 * sites + 1)
            self.assertEqual(before.kwargs, {"fresh": True})
            self.assertEqual(after.kwargs, {"fresh": True})
        eq(visits[expected], [2] + [1] * 11)
        eq(state[expected], visits[expected])
        eq(state[self.freq == 4], 0)


class ConfirmGradeTest(unittest.TestCase):
    def setUp(self):
        grid = (64, 4, 64, 5)
        decisions = np.zeros((*grid, 16), np.uint8)
        decisions[..., :8] = 1
        decisions[:, 0, :, 1, 7] = 0
        decisions[:, 0, :32, 2, 7] = 0
        decisions[:, 1, :48, 1, 8] = 1
        decisions[:, 1, :32, 2, 8] = 1
        decisions[:, 1, :16, 4, 8] = 1
        # A poor early transient result must not obscure the final 16-step recovery.
        decisions[:, 2, :48, 4, 7] = 0
        decisions[:, 2, 48:52, 4, 8] = 1
        self.raw = {
            "change": np.ones((64, 4, 64, 16, 2), np.uint8),
            "decision": decisions,
            "wall": np.full(grid, 10000, np.int64),
            "cpu": np.full(grid, 7000, np.int64),
            "calls": np.full(grid, 2, np.int8),
        }

    def test_exact_gain_loss_and_recovery_thresholds(self):
        score = s.grade(self.raw)
        eq(score["effect"], [0.5, -0.5, 0.5, -0.25, 0.25, -0.25, -0.5, 0.5])
        eq(score["quarter"][2, 4], [7, 7, 7, 8.25])
        self.assertTrue(score["adopt"])
        self.assertTrue(score["recover"])
        hits = self.raw["decision"].sum(-1, dtype=np.int64)
        for key, value in audit._summary(self.raw, hits).items():
            eq(score[key], value)

    def test_each_gate_can_fail_independently(self):
        # One changed answer breaks one inclusive boundary at a time.
        for index, adopt in (
            ((1, 0, 0, 8), False),
            ((0, 63, 2, 7), False),
            ((1, 63, 1, 8), False),
            ((2, 48, 4, 8), True),
            ((1, 0, 4, 8), True),
        ):
            with self.subTest(index=index):
                key = (0, *index)
                self.raw["decision"][key] ^= 1
                score = s.grade(self.raw)
                self.assertEqual(bool(score["adopt"]), adopt)
                self.assertEqual(bool(score["recover"]), not adopt)
                self.raw["decision"][key] ^= 1

    def test_tied_retained_accuracy_against_one_requires_positive_lower_bound(self):
        decisions = self.raw["decision"]
        decisions[:, 0, :, 1] = decisions[:, 0, :, 2]
        score = s.grade(self.raw)
        eq(score["ci"][2], [0, 0])
        self.assertFalse(score["adopt"])
        self.assertTrue(score["recover"])
