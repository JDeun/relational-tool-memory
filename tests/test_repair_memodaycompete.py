"""R9343–47. Competing explanations must share observations and recover after repair."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaycompete_audit as audit
import rtm_repair_memodaycompete_data as m
from rtm_repair_memodaycompete_policy import phases, select

eq = np.testing.assert_array_equal


class CompetingVotesTest(unittest.TestCase):
    def setUp(self):
        # The historical groups are even and odd addresses. Both institutions
        # contribute two probes to each group. The recent sign is always -1.
        self.episodes = np.ones((1, 32, 32), np.int8)
        self.episodes[:, 16:, 1::2] = -1
        self.totals = np.zeros((1, 2, 32), np.int64)
        self.totals[:, 1] = -8
        sites = np.array([[0, 1, 2, 3, 16, 17, 18, 19]])
        votes = np.array(
            [
                [1, -1, 1, -1, 1, -1, 1, -1],
                [1, 1, 1, 1, -1, -1, -1, -1],
                [1, 1, 1, -1, 1, -1, -1, -1],
                [1] * 8,
                [-1] * 8,
                [-1, 1, -1, 1, -1, 1, -1, 1],
            ],
            dtype=np.int8,
        )
        probe = np.zeros((1, 6, 32), dtype=np.int8)
        probe[0][:, sites[0]] = -votes
        self.live = {"probe": probe, "order": sites, "damage": np.array([1])}

    def test_strict_preference_and_nonzero_tie_break(self):
        with patch.object(
            m, "read", side_effect=AssertionError("Unexpected private input")
        ):
            group, prefer, sign = select(self.episodes, self.totals, self.live["probe"])
        eq(group[0], np.arange(32) % 2 == 0)
        eq(prefer[0], [True, False, False, False, False, True])
        eq(sign[:, :, 6], np.where(prefer[..., None], sign[:, :, 2], sign[:, :, 1]))
        # In world 2, both explanations score |2| + |-2|, but only the
        # institutional majority switches the unobserved odd address 5.
        eq(sign[0, 2, [1, 2, 6], 5], [-1, 1, -1])
        eq(sign[0, 0, [1, 2, 6], 4], [1, -1, -1])

    def test_one_bad_vote_changes_the_winner_and_repair_restores_it(self):
        original = self.live["probe"].copy()
        replies = phases(self.live)
        eq(self.live["probe"], original)
        eq(replies[:, 0], original)
        eq(replies[:, 2], original)
        eq(np.count_nonzero(replies[:, 1] != original, axis=-1), 1)
        results = [
            select(self.episodes, self.totals, row) for row in replies.swapaxes(0, 1)
        ]
        self.assertFalse(results[0][1][0, 2])
        self.assertTrue(results[1][1][0, 2])
        self.assertNotEqual(results[0][2][0, 2, 6, 5], results[1][2][0, 2, 6, 5])
        for clean, restored in zip(results[0], results[2], strict=True):
            eq(clean, restored)

    def test_undisputed_addresses_do_not_vote_but_are_corrected(self):
        # Address 1 is the only damaged reply. Its two windows now agree.
        self.totals[0, 1, 1] = 0
        clean, bad, _ = phases(self.live).swapaxes(0, 1)
        _, prefer, sign = select(self.episodes, self.totals, clean)
        _, changed, edited = select(self.episodes, self.totals, bad)
        eq(prefer, changed)
        eq(sign[..., 1], -edited[..., 1])
        eq(sign[..., np.arange(32) != 1], edited[..., np.arange(32) != 1])


class CompetingRecordsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = m.read(9343)
        cls.live = m.read(9344)
        cls.policy = m.read(9345)

    def test_fresh_streams_and_seeded_run_order(self):
        earlier = m.latent.read(9338)
        for key in ("packed", "episodes"):
            old = {row.tobytes() for row in earlier[key]}
            fresh = {row.tobytes() for row in self.bank[key]}
            self.assertEqual(len(fresh), 128)
            self.assertTrue(fresh.isdisjoint(old))
        rng = np.random.default_rng(934401)
        eq(self.live["runOrder"], np.stack([rng.permutation(6) for _ in range(128)]))
        eq(self.live["damage"], np.random.default_rng(934402).integers(8, size=128))

    def test_all_seven_strategies_share_the_same_eight_visible_replies(self):
        order = self.live["order"]
        selected = np.zeros((128, 32), bool)
        np.put_along_axis(selected, order, True, axis=1)
        eq(selected.sum(-1), 8)
        clean = np.where(selected[:, None], self.bank["truth"], 0)
        eq(self.live["probe"], clean)
        corrupted = clean.copy()
        for i, offset in enumerate(self.live["damage"]):
            corrupted[i, :, order[i, offset]] *= -1
        expected = np.stack((clean, corrupted, clean), axis=1)
        answers = self.policy["sign"]
        eq(
            np.where(selected[:, None, None, None], answers, 0),
            np.broadcast_to(expected[:, :, :, None], answers.shape),
        )
        eq(answers[:, 0], answers[:, 2])
        eq(self.policy["prefer"][:, 0], self.policy["prefer"][:, 2])

    def test_replay_needs_neither_private_partition_nor_other_streams(self):
        # Isolate nonadjacent streams in reverse order, excluding hidden and rotated.
        rows = np.array([127, 65, 11, 0])
        episodes = self.bank["episodes"][rows]
        totals = self.bank["totals"][rows]
        probe = self.live["probe"][rows]
        with patch.object(
            m, "read", side_effect=AssertionError("Unexpected private input")
        ):
            group, prefer, sign = select(episodes, totals, probe)
        eq(group, self.policy["group"][rows])
        eq(prefer, self.policy["prefer"][rows, 0])
        eq(sign, self.policy["sign"][rows, 0])
        # Exchange one member on each side, keeping group counts unchanged.
        # This changes membership, not just the names of the two groups.
        private = self.bank.copy()
        for key in ("hidden", "rotated"):
            altered = self.bank[key].copy()
            for row in altered.reshape(-1, 16):
                row[[row.argmax(), row.argmin()]] ^= True
            private[key] = altered
        audit.check(private, self.live, self.policy)

    def test_audit_rejects_tampering_even_in_damaged_phase(self):
        audit.check(self.bank, self.live, self.policy)
        prefer = self.policy["prefer"].copy()
        prefer[0, 1, 3] ^= True
        with self.assertRaises(AssertionError):
            audit.check(self.bank, self.live, self.policy | {"prefer": prefer})
        sign = self.policy["sign"].copy()
        unseen = np.flatnonzero(self.live["probe"][0, 3] == 0)[0]
        sign[0, 1, 3, 6, unseen] *= -1
        with self.assertRaises(AssertionError):
            audit.check(self.bank, self.live, self.policy | {"sign": sign})

    def test_original_truth_and_outcomes_restore_exactly(self):
        score = m.read(9346)
        hits, relation = score["hits"], score["relation"]
        self.assertEqual(hits.shape, (128, 3, 6, 7, 2, 7))
        self.assertEqual(relation.shape, (128, 3, 6, 7))
        self.assertEqual(hits.dtype, np.int64)
        self.assertEqual(relation.dtype, np.int64)
        expected = (self.policy["sign"] == self.bank["truth"][:, None, :, None]).sum(-1)
        eq(relation, expected)
        eq(relation[:, 0], relation[:, 2])
        eq(hits[:, 0], hits[:, 2])
        self.assertTrue(((0 <= hits) & (hits <= 512)).all())
        prefer = self.policy["prefer"]
        eq(
            hits[:, :, :, 6],
            np.where(prefer[..., None, None], hits[:, :, :, 2], hits[:, :, :, 1]),
        )
        eq(hits[..., 1], np.repeat(hits[:, :, :, :1, :, 1], 7, axis=3))
        self.assertTrue(m.read(9347)["reproduced"])
