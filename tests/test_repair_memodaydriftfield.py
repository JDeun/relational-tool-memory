"""Synthetic controls for R9277–79. No live database or model is needed."""

import unittest
from unittest.mock import Mock

import numpy as np
import rtm_repair_memodaydriftfield_measure as m
from rtm_repair_memodaydriftfield_score import grade
from rtm_repair_memodaydriftfield_verify import _replay

eq = np.testing.assert_array_equal
close = np.testing.assert_allclose


class DriftFieldTest(unittest.TestCase):
    def setUp(self):
        self.counts = np.tile([1, 7], (16, 1))
        self.counts[:4] = 4
        self.past = np.tile([0, 1, 1, 0], 4).astype(np.uint8)
        self.first = np.arange(16, dtype=np.uint8) % 2
        self.p = self.counts[np.arange(16), self.first] / 8
        self.tie = np.r_[4, 3, 2, 1, 0, 5:16]

    def step(self, arm, q, tie, first, second):
        # The mock returns absolute source identities. The policy must recover
        # changes relative to each site's own prior source in both rounds.
        answers = (np.column_stack((first, second)) ^ self.past[:, None]).ravel()
        db = Mock()
        db.observe.side_effect = lambda ids, fresh: answers[ids].tolist()
        sites, bits, decision, after, calls = m.step(
            db, self.past, self.counts, q, tie, arm
        )
        self.assertEqual(calls, 2)
        self.assertEqual(db.observe.call_count, 2)
        for call, indices in zip(
            db.observe.call_args_list, (np.arange(0, 32, 2), 2 * sites + 1), strict=True
        ):
            eq(call.args[0], indices)
            self.assertEqual(call.kwargs, {"fresh": True})
        eq(bits, np.r_[first, second[sites]])
        eq(decision[sites], second[sites])
        return sites, decision, after

    def test_mixed_policies_reserve_a_single_exploration_slot(self):
        eq(m.pick(0, self.p, self.tie), [3, 2, 1, 0])
        eq(m.pick(1, self.p, self.tie), [4, 3, 2, 1])
        for arm in (2, 3, 4):
            eq(m.pick(arm, self.p, self.tie), [3, 2, 1, 4])
            eq(m.pick(arm, np.full(16, 0.5), self.tie), self.tie[:4])
        with self.assertRaises(ValueError):
            m.pick(5, self.p, self.tie)

    def test_only_observed_sites_supply_likelihoods_then_hazard_reaches_all(self):
        q = np.full(16, 0.25)
        sites = np.array([4, 5, 6, 1])
        seen = np.array([1, 0, 0, 1])
        expected = q.copy()
        # A surprising bit multiplies prior odds by seven. An unsurprising
        # one divides them by seven. The fair site supplies zero information.
        expected[sites] = [0.7, 0.7, 1 / 22, 0.25]
        for arm in (1, 3):
            close(m.revise(q, self.p, sites, seen, arm), expected)
        close(m.revise(q, self.p, sites, seen, 4), 0.02 + 0.96 * expected)
        eq(q, 0.25)

    def test_replies_override_only_the_four_queried_predictions(self):
        second = (self.p <= 0.5).astype(np.uint8)
        for arm in range(5):
            prior = np.zeros(16) if arm in (0, 2) else np.full(16, 0.25)
            sites, decision, after = self.step(arm, prior, self.tie, self.first, second)
            eq(np.flatnonzero(decision != (self.p > 0.5)), np.sort(sites))
            if arm in (0, 2):
                eq(after, 0)
        # Exact ties keep the existing source even at high-frequency sites.
        sites, decision, _ = self.step(
            3, np.full(16, 0.5), self.tie, self.first, second
        )
        eq(np.delete(decision, sites), 0)

    def test_identical_probes_only_change_future_answers_when_trust_updates(self):
        second = np.ones(16, np.uint8)
        next_tie = np.r_[5, 3, 2, 1, 0, 4, 6:16]
        for arm in (2, 3, 4):
            prior = np.full(16, 0.0 if arm == 2 else 0.25)
            sites, now, after = self.step(arm, prior, self.tie, self.first, second)
            eq(sites, [3, 2, 1, 4])
            self.assertEqual(now[4], 1)
            self.assertAlmostEqual(after[4], {2: 0, 3: 0.7, 4: 0.692}[arm])
            for first_bit in (0, 1):
                first = self.first.copy()
                first[4] = first_bit
                sites, later, q = self.step(arm, after, next_tie, first, 1 - second)
                eq(sites, [3, 2, 1, 5])
                self.assertEqual(later[4], first_bit ^ (arm != 2))
                self.assertAlmostEqual(q[4], {2: 0, 3: 0.7, 4: 0.68432}[arm])
            if arm == 3:
                # Rechecking the opposite reply cancels the first observation.
                _, _, restored = self.step(arm, q, self.tie, self.first, 1 - second)
                self.assertAlmostEqual(restored[4], 0.25)

    def test_hazard_lets_fresh_evidence_overturn_old_repeated_observations(self):
        away = np.r_[5, 3, 2, 1, 0, 4, 6:16]
        flipped = np.ones(16, np.uint8)
        restored = np.zeros(16, np.uint8)
        for arm in (3, 4):
            q = np.full(16, 0.25)
            for _ in range(2):
                _, _, q = self.step(arm, q, self.tie, self.first, flipped)
            for _ in range(20):
                _, prediction, q = self.step(arm, q, away, self.first, restored)
                self.assertEqual(prediction[4], 1)
            # A fresh reply corrects both decisions immediately. Only hazard
            # now trusts the original relationship on the next unqueried turn.
            _, now, q = self.step(arm, q, self.tie, self.first, restored)
            self.assertEqual(now[4], 0)
            self.assertEqual(q[4] > 0.5, arm == 3)
            _, next_turn, _ = self.step(arm, q, away, self.first, restored)
            self.assertEqual(next_turn[4], arm == 3)

    def test_replay_tracks_regimes_separately_and_uses_pre_query_prior(self):
        p = np.tile(self.p, (64, 1))
        sites = np.tile([3, 2, 1, 5], (64, 5, 1))
        sites[0, :, -1] = 4
        replies = np.zeros((4, 64, 5, 4), np.uint8)
        replies[1, 0, :, -1] = 1
        priors, decisions = _replay(p, sites, replies)
        eq(priors[:, 0, 3, 4], 0.25)
        close(priors[:, 1, 3, 4], [1 / 22, 0.7, 1 / 22, 1 / 22])
        eq(decisions[:, 1, 3, 4], [0, 1, 0, 0])
        eq(decisions[:, 1, 2, 4], 0)
        self.assertAlmostEqual(priors[1, 63, 4, 4], 0.5 + 0.2 * 0.96**63)


def fixture():
    shape = (64, 4, 64, 5)
    decision = np.zeros((*shape, 16), np.uint8)
    decision[..., :8] = 1
    decision[:, 0, :32, 3, 7] = 0
    decision[:, 1, :32, 3, 8] = 1
    decision[:, 1, :16, 4, 8] = 1
    decision[:, 2, :48, 3, 8] = 1
    decision[:, 2, 48:52, 4, 8] = 1
    decision[:, 3, :, 3, 7] = 0
    change = np.zeros((64, 4, 64, 16, 2), np.uint8)
    change[..., 1] = 1
    wall = np.full(shape, 1000, np.int64)
    wall[:, 1, 60:, 3] = 17000
    cpu = np.full(shape, 500, np.int64)
    cpu[:, 1, :, 3] = 700
    return {
        "decision": decision,
        "change": change,
        "calls": np.full(shape, 2, np.int8),
        "wall": wall,
        "cpu": cpu,
    }


class DriftFieldScoreTest(unittest.TestCase):
    def test_thresholds_are_inclusive_and_recovery_uses_only_last_quarter(self):
        out = grade(fixture())
        expected = [0.5, -0.5, 0.25, -0.25, 0.5, -1]
        eq(out["effect"], expected)
        eq(out["ci"], np.repeat(np.array(expected)[:, None], 2, axis=1))
        eq(out["hits"][1], [8, 8, 8, 8.5, 8.25])
        eq(out["quarter"][2, 3], [9, 9, 9, 8])
        eq(out["quarter"][2, 4], [8, 8, 8, 8.25])
        self.assertTrue(out["adopt"])
        self.assertTrue(out["recover"])

    def test_one_extra_miss_blocks_only_the_corresponding_claim(self):
        for regime, time, arm, site, blocked in (
            (1, 0, 3, 8, "adopt"),
            (0, 32, 3, 7, "adopt"),
            (2, 48, 4, 8, "recover"),
            (1, 0, 4, 8, "recover"),
        ):
            with self.subTest(regime=regime, time=time, arm=arm):
                raw = fixture()
                raw["decision"][0, regime, time, arm, site] = 0
                out = grade(raw)
                self.assertEqual(out["adopt"], blocked != "adopt")
                self.assertEqual(out["recover"], blocked != "recover")

    def test_concentrated_gains_fail_the_history_interval(self):
        raw = fixture()
        d = raw["decision"]
        d[:, 1, :, 3:5] = d[:, 1, :, :1]
        d[:3, 1, :, 0, 4:] = 0
        d[:2, 1, :, 3:5] = 1
        d[2, 1, :, 3:5, :12] = 1
        d[:, 2, 48:, 4, 8:] = 0
        d[:2, 2, 48:, 4] = 1
        out = grade(raw)
        eq(out["effect"][[0, 2]], [0.5, 0.25])
        eq(out["ci"][[0, 2], 0], [0, 0])
        self.assertFalse(out["adopt"])
        self.assertFalse(out["recover"])

    def test_timing_units_and_query_budget(self):
        out = grade(fixture())
        eq(out["wallUs"][1], [1, 1, 1, 2, 1])
        eq(out["cpuUs"][1], [0.5, 0.5, 0.5, 0.7, 0.5])
        eq(out["p95Us"][1], [1, 1, 1, 17, 1])
        eq(out["p95Us"][2], 1)
        for name, value in (("calls", 1), ("calls", 3), ("wall", 0), ("cpu", -1)):
            raw = fixture()
            raw[name][-1, -1, -1, -1] = value
            with self.assertRaises(ValueError):
                grade(raw)
