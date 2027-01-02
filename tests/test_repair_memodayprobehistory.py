"""R9333–37. Fixed-budget source probes, local trust and paired reader outcomes."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayprobehistory_data as m
from rtm_repair_memodayprobehistory_policy import choose

eq = np.testing.assert_array_equal


class ProbeHistoryPolicyTest(unittest.TestCase):
    def setUp(self):
        # Full history is negative but the older window votes +1 at every address.
        self.totals = np.empty((1, 3, 2, 32), np.int64)
        self.totals[:, :, 0] = -6
        self.totals[:, :, 1] = -8
        self.sites = [0, 1, 2, 3, 16, 17, 18, 19]
        self.probe = np.zeros((1, 3, 4, 32), np.int8)
        self.probe[..., self.sites] = [-1, -1, -1, -1, 1, 1, 1, 1]

    def test_pooled_tie_but_opposite_local_majorities(self):
        with patch.object(
            m, "read", side_effect=AssertionError("Unexpected data lookup")
        ):
            decision = choose(self.totals, self.probe)
        self.assertEqual(decision.shape, (1, 3, 4, 5, 32))
        self.assertEqual(decision.dtype, np.int8)
        for site, expected in ((4, [1, -1, 1, -1, -1]), (20, [1, -1, 1, 1, 1])):
            eq(decision[..., site], np.broadcast_to(expected, (1, 3, 4, 5)))
        for site in self.sites:
            eq(
                decision[..., site],
                np.broadcast_to(self.probe[..., site, None], decision.shape[:-1]),
            )

    def test_mixed_opposition_and_strict_majority_are_distinct(self):
        self.probe[..., self.sites] = [-1, -1, -1, 1, -1, -1, 1, 1]
        result = choose(self.totals, self.probe)
        eq(result[..., 2, [4, 20]], -1)
        eq(result[..., 3, 4], -1)
        eq(result[..., 3, 20], 1)
        eq(result[..., 4, [4, 20]], 1)

    def test_only_disputed_probes_vote_and_unanimity_needs_two(self):
        # Six agreements and one dissenting world must not enter the vote.
        self.totals[:, :, :, [1, 2, 3, 17, 18, 19]] = 0
        self.probe[..., self.sites] = [-1, 1, 1, 1, -1, 1, 1, 1]
        self.probe[:, :, 3, 0] = 1
        result = choose(self.totals, self.probe)
        eq(result[:, :, :3, 2:4, 4], -1)
        eq(result[:, :, 3, 2:4, 4], 1)
        eq(result[..., 3, 20], -1)
        eq(result[..., 4, [4, 20]], 1)
        self.totals[:, :, 0, 1], self.totals[:, :, 1, 1] = -6, -8
        self.probe[..., 1] = -1
        more = choose(self.totals, self.probe)
        eq(more[:, :, :3, 4, 4], -1)
        eq(more[:, :, 3, 4, 4], 1)
        eq(more[..., 3:, 16:], result[..., 3:, 16:])

    def test_identical_probes_ignore_unseen_world_truth_and_resolve_window_ties(self):
        self.totals[:, :, 0, 4], self.totals[:, :, 1, 4] = -4, 0
        self.totals[:, :, 0, 5], self.totals[:, :, 1, 5] = -8, -8
        # Worlds disagree on every unexamined address but supply identical evidence.
        worlds = np.broadcast_to(
            np.array([1, -1, 1, -1], np.int8)[:, None], (4, 32)
        ).copy()
        worlds[:, self.sites] = self.probe[0, 0][:, self.sites]
        observed = np.where(self.probe != 0, worlds, 0).astype(np.int8)
        out = choose(self.totals, observed)
        eq(out, np.repeat(out[:, :, :1], 4, axis=2))
        eq(out[..., 4], -1)
        eq(out[..., 0, 5], 1)
        eq(out[..., 1, 5], -1)

    def test_reject_malformed_evidence_and_unmatched_probe_counts(self):
        for site, value in ((1, 0), (5, 1), (17, 2)):
            with self.subTest(site=site, value=value):
                bad = self.probe.copy()
                bad[0, 1, 2, site] = value
                with self.assertRaises(ValueError):
                    choose(self.totals, bad)


class ProbeHistoryRecordsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = m.read(9333)
        cls.live = m.read(9334)
        cls.policy = m.read(9335)

    def test_reconstruct_nested_totals_from_packed_observations(self):
        packed = self.bank["packed"]
        self.assertEqual(packed.shape, (128, 4096, 4))
        self.assertEqual(packed.dtype, np.uint8)
        totals = self.bank["totals"]
        self.assertEqual(totals.shape, (128, 3, 2, 32))
        self.assertEqual(totals.dtype, np.int64)
        for i, tape in enumerate(packed):
            events = 2 * np.unpackbits(tape, axis=1).astype(np.int8) - 1
            for j, n in enumerate((16, 256, 4096)):
                eq(totals[i, j, 0], events[-n:].sum(0))
                eq(totals[i, j, 1], events[-8:].sum(0))

    def test_four_worlds_respect_each_institutions_affected_sites(self):
        old, affected, truth = (self.bank[k] for k in ("oldTruth", "affected", "truth"))
        self.assertEqual(old.shape, (128, 32))
        self.assertEqual(old.dtype, np.int8)
        self.assertEqual(affected.shape, old.shape)
        self.assertEqual(affected.dtype, np.bool_)
        self.assertEqual(truth.shape, (128, 4, 32))
        self.assertEqual(truth.dtype, np.int8)
        eq(np.abs(old), 1)
        eq(np.abs(truth), 1)
        eq(affected.reshape(128, 2, 16).sum(-1), 8)
        changed = truth != old[:, None]
        eq(changed[:, 0], affected)
        eq(changed[:, 1], False)
        eq(changed & ~affected[:, None], False)
        by_tenant = changed[:, 3].reshape(128, 2, 16).sum(-1)
        eq(np.sort(by_tenant, axis=1), np.tile([0, 8], (128, 1)))

    def test_preprobe_ranking_and_complementary_worlds(self):
        total, recent = self.bank["totals"].transpose(2, 0, 1, 3)
        old = np.where(total - recent < 0, -1, 1)
        latest = np.where(recent != 0, np.sign(recent), old)
        tie = np.broadcast_to(self.bank["tie"][:, None], recent.shape)
        ranked = np.lexsort((tie, -np.abs(recent), latest == old), axis=-1)
        eq(self.live["order"], ranked[..., :8])
        # Before any probe, a common prediction must be right exactly once
        # on each affected address across the permanent and false-alarm worlds.
        for estimate in (old, latest):
            outcomes = estimate[:, :, None] == self.bank["truth"][:, None, :2]
            affected = self.bank["affected"][:, None, None, :]
            eq((outcomes & affected).sum((2, 3)), 16)

    def test_common_eight_probes_and_visible_replies_reproduce_all_decisions(self):
        order, probe = self.live["order"], self.live["probe"]
        self.assertEqual(order.shape, (128, 3, 8))
        self.assertEqual(order.dtype, np.int64)
        self.assertEqual(probe.shape, (128, 3, 4, 32))
        self.assertEqual(probe.dtype, np.int8)
        self.assertTrue(((0 <= order) & (order < 32)).all())
        self.assertTrue((np.diff(np.sort(order, axis=-1), axis=-1) > 0).all())
        selected = np.zeros((128, 3, 32), bool)
        np.put_along_axis(selected, order, True, axis=-1)
        expected = np.where(selected[:, :, None], self.bank["truth"][:, None], 0)
        eq(probe, expected)
        eq(np.count_nonzero(probe, axis=-1), 8)
        rng = np.random.default_rng(933401)
        eq(self.live["runOrder"], np.stack([rng.permutation(12) for _ in range(128)]))
        for key in ("wall", "cpu"):
            self.assertEqual(self.live[key].shape, (128, 3, 4))
            self.assertEqual(self.live[key].dtype, np.int64)
            self.assertTrue((self.live[key] > 0).all())
        signs = self.policy["sign"]
        self.assertEqual(signs.shape, (128, 3, 4, 5, 32))
        self.assertEqual(signs.dtype, np.int8)
        eq(signs, choose(self.bank["totals"], probe))
        eq(
            np.where(probe[..., None, :] != 0, signs, 0),
            np.broadcast_to(probe[..., None, :], signs.shape),
        )

    def test_hits_from_each_source_payoff_and_disabled_reader_invariance(self):
        pay = self.policy["payoff"]
        self.assertEqual(pay.shape, (2, 7, 16, 2, 2))
        self.assertEqual(pay.dtype, np.int64)
        self.assertTrue(((0 <= pay) & (pay <= 16)).all())
        eq(pay[:, 1, :, 0], pay[:, 1, :, 1])
        hits = m.read(9336)["hits"]
        self.assertEqual(hits.shape, (128, 3, 4, 5, 2, 7))
        self.assertEqual(hits.dtype, np.int64)
        actual = self.bank["truth"][:, None, :, None, :]
        expected = np.zeros_like(hits)
        for predicted, true in np.ndindex(2, 2):
            matches = (self.policy["sign"] == 1 - 2 * predicted) & (
                actual == 1 - 2 * true
            )
            counts = matches.reshape(128, 3, 4, 5, 2, 16).sum(-2)
            expected += np.einsum("...c,mrc->...mr", counts, pay[..., predicted, true])
        eq(hits, expected)
        self.assertTrue(((0 <= hits) & (hits <= 512)).all())
        eq(hits[..., 1], np.repeat(hits[:, :, :, :1, :, 1], 5, axis=3))
        self.assertTrue(m.read(9337)["reproduced"])
