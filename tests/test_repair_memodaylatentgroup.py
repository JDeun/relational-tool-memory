"""R9338–42. Test latent group discovery, probe isolation and source choices."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaylatentgroup_audit as audit
import rtm_repair_memodaylatentgroup_data as m
from rtm_repair_memodaylatentgroup_policy import choose

eq = np.testing.assert_array_equal


class LatentGroupPolicyTest(unittest.TestCase):
    def setUp(self):
        # Even and odd addresses cut across both institutions. The first half of
        # incidents are common to everyone and the other half separate the groups.
        self.even = np.arange(32) % 2 == 0
        self.episodes = np.ones((1, 32, 32), np.int8)
        self.episodes[0, 16:, 1::2] = -1
        self.totals = np.zeros((1, 2, 32), np.int64)
        self.totals[:, 1] = -8
        self.probe = np.zeros((1, 6, 32), np.int8)
        self.probe[..., [0, 2, 16, 18]] = -1
        self.probe[..., [1, 3, 17, 19]] = 1

    def test_latent_groups_cross_institutions_without_access_to_truth(self):
        with patch.object(m, "read", side_effect=AssertionError("Unexpected lookup")):
            result = choose(self.episodes, self.totals, self.probe)
        eq(result["group"], self.even[None])
        # Both institutional votes and the pooled vote tie. Only the two group
        # rules and raw similarity discover which unprobed addresses switched.
        expected = np.ones((1, 6, 6, 32), np.int8)
        expected[:, :, 2:5, ::2] = -1
        eq(
            result["sign"],
            np.where(self.probe[:, :, None] != 0, self.probe[:, :, None], expected),
        )

    def test_only_group_discovery_centers_the_incident_vectors(self):
        self.episodes[0, :28] = 1
        self.probe[0, 0, 18] = 1
        result = choose(self.episodes, self.totals, self.probe)
        eq(result["group"], self.even[None])
        # At an unseen even site the group votes 3:1. Raw similarity instead
        # scores 2*32 - 4*24, because the 28 shared incidents still count.
        eq(result["sign"][0, 0, :, 4], [1, 1, -1, 1, 1, 1])
        eq(result["sign"][0, 1:, 3, 4], -1)
        eq(result["sign"][0, 0, :, 18], 1)

    def test_disputed_votes_only_and_two_supporters_for_unanimity(self):
        self.totals[0, 1, [2, 16, 18]] = 0
        single = choose(self.episodes, self.totals, self.probe)
        eq(single["sign"][0, :, 2, 4], -1)
        eq(single["sign"][0, :, 3, 4], 1)
        self.totals[0, 1, 2] = -8
        pair = choose(self.episodes, self.totals, self.probe)
        eq(pair["sign"][0, :, 3, 4], -1)
        # A fresh answer still overrides every method, even on an agreement.
        eq(pair["sign"][0, :, :, 16], -1)

    def test_no_world_can_exceed_or_underspend_the_eight_probe_budget(self):
        for site, replacement in ((0, 0), (4, 1)):
            bad = self.probe.copy()
            bad[0, -1, site] = replacement
            with self.assertRaises(ValueError):
                choose(self.episodes, self.totals, bad)


class LatentGroupRecordsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = m.read(9338)
        cls.live = m.read(9339)
        cls.policy = m.read(9340)

    def test_episode_order_and_per_incident_sign_labels_do_not_matter(self):
        episodes = self.bank["episodes"]
        polarity = np.where(np.arange(32) % 3 == 1, -1, 1).astype(np.int8)
        for transformed in (
            episodes[:, ::-1].copy(),
            episodes * polarity[None, :, None],
        ):
            with patch.object(
                m, "read", side_effect=AssertionError("Unexpected lookup")
            ):
                result = choose(transformed, self.bank["totals"], self.live["probe"])
            eq(result["group"], self.policy["group"])
            eq(result["sign"], self.policy["sign"])

    def test_hidden_and_rotated_worlds_preserve_the_same_public_history(self):
        affected = self.bank["affected"]
        changed = self.bank["truth"] != self.bank["oldTruth"][:, None]
        eq(changed[:, 3], affected)
        eq(changed[:, 4], False)
        eq(changed & ~affected[:, None], False)
        split = changed[:, 5].reshape(128, 2, 16).sum(-1)
        eq(np.sort(split, axis=1), np.tile([0, 8], (128, 1)))
        for world, name in enumerate(("hidden", "rotated")):
            group = self.bank[name]
            self.assertEqual(group.shape, (128, 32))
            self.assertEqual(group.dtype, np.bool_)
            eq(group.reshape(128, 2, 16).sum(-1), 8)
            # Either group can be assigned the changing role in each history.
            first = (changed[:, world] == (affected & group)).all(-1)
            second = (changed[:, world] == (affected & ~group)).all(-1)
            eq(first | second, True)

    def test_recover_eight_observations_from_the_public_ranking(self):
        episodes = self.bank["episodes"]
        self.assertEqual(episodes.shape, (128, 32, 32))
        eq(np.abs(episodes), 1)
        total, last = self.bank["totals"].transpose(1, 0, 2)
        for i, tape in enumerate(self.bank["packed"]):
            signs = 2 * np.unpackbits(tape, axis=-1).astype(np.int8) - 1
            eq(total[i], signs.sum(0))
            eq(last[i], signs[-8:].sum(0))
        old = np.where(total >= last, 1, -1)
        recent = np.where(last == 0, old, np.sign(last))
        order = np.lexsort((self.bank["tie"], -np.abs(last), old == recent), axis=-1)[
            :, :8
        ]
        eq(self.live["order"], order)
        rng = np.random.default_rng(933901)
        eq(self.live["runOrder"], np.stack([rng.permutation(6) for _ in range(128)]))
        selected = np.zeros((128, 32), bool)
        np.put_along_axis(selected, order, True, axis=1)
        probe = self.live["probe"]
        eq(np.count_nonzero(probe, axis=-1), 8)
        eq(probe, np.where(selected[:, None], self.bank["truth"], 0))
        observed = np.where(selected[:, None, None], self.policy["sign"], 0)
        eq(observed, np.broadcast_to(probe[:, :, None], observed.shape))

    def test_audit_rejects_a_fabricated_reply_at_an_unconfirmed_address(self):
        audit.check(self.bank, self.live, self.policy)
        forged = self.live["probe"].copy()
        address = np.flatnonzero(forged[0, 0] == 0)[0]
        # Keep the budget at eight so the mismatch must be in the addresses.
        forged[0, 0, self.live["order"][0, 0]] = 0
        forged[0, 0, address] = self.bank["truth"][0, 0, address]
        with self.assertRaises(AssertionError):
            audit.check(self.bank, self.live | {"probe": forged}, self.policy)

    def test_hits_and_disabled_memory_are_consistent_across_policies(self):
        hits = m.read(9341)["hits"]
        self.assertEqual(hits.shape, (128, 6, 6, 2, 7))
        self.assertTrue(((hits >= 0) & (hits <= 512)).all())
        eq(hits[..., 1], np.repeat(hits[:, :, :1, :, 1], 6, axis=2))
        self.assertTrue(m.read(9342)["reproduced"])
