"""R9356–59. Compare unique and ambiguous explanations for a suspicious reply."""

import unittest
from itertools import combinations

import numpy as np
import rtm_repair_memodayprobeagain_data as previous
import rtm_repair_memodayuniquereply_audit as audit
import rtm_repair_memodayuniquereply_data as m

eq = np.testing.assert_array_equal
GRID = (128, 6, 3, 4)


def _targets(votes, institutional, learned):
    """Enumerate possible group directions, then remove one contribution at a time."""
    # Two equal directions give constant predictions. Opposing directions give
    # the partition itself or its complement. Neither needs a hidden label.
    patterns = np.stack((np.ones(7, int), institutional, learned))
    patterns = np.vstack((patterns, -patterns))
    contributions = votes[..., :, None] * patterns.T
    full = contributions.sum(-2)
    original = full.max(-1)
    dropped = (full[..., None, :] - contributions).max(-1)
    best = dropped.argmax(-1)
    loose = np.where(dropped.max(-1) > original, best, 7)
    strict = (
        (np.count_nonzero(votes, axis=-1) == 7)
        & (original < 6)
        & ((dropped == 6).sum(-1) == 1)
    )
    return np.where(strict, best, 7), loose


class UniqueReplyBoundaryTest(unittest.TestCase):
    def test_single_suspect_two_tied_suspects_and_unanimity(self):
        sites = np.array([0, 1, 2, 3, 4, 16, 17, 18])
        institution = np.arange(32) < 16
        learned = institution.copy()
        learned[[4, 19]] ^= True
        masks = np.array([[institution, ~institution], [learned, ~learned]])
        first = np.zeros((3, 32), np.int8)
        first[:, sites[:7]] = 1
        first[0, 0] = -1
        # Either 16 or 17 can be omitted to make institution votes consistent.
        # The loose rule keeps the earlier rank, the strict rule takes a new site.
        first[1, 17] = -1
        recent = np.ones(32, np.int64)
        actual = audit._last(first, sites, 3, -recent, recent, masks)
        eq(actual, [[18, 3, 0, 0], [18, 18, 18, 16], [18, 18, 18, 18]])


class UniqueReplyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = m.read(9356)
        cls.raw = m.read(9357)

    def test_new_streams_and_registered_seeds(self):
        earlier = previous.read(9352)
        for key in ("episodes", "packed"):
            old = {row.tobytes() for row in earlier[key]}
            fresh = {row.tobytes() for row in self.bank[key]}
            self.assertEqual(len(fresh), 128)
            self.assertTrue(fresh.isdisjoint(old))
        rng = np.random.default_rng(935701)
        eq(self.raw["runOrder"], np.stack([rng.permutation(72) for _ in range(128)]))
        eq(self.raw["damage"], np.random.default_rng(935702).integers(8, size=128))
        eq(self.raw["random"], np.random.default_rng(935703).integers(7, size=128))
        for key in ("wall", "cpu"):
            self.assertEqual(self.raw[key].shape, GRID)
            self.assertEqual(self.raw[key].dtype, np.int64)
            self.assertTrue((self.raw[key] > 0).all())

    def test_prefix_is_shared_and_does_not_reveal_persistent_errors(self):
        order, first, last = (self.raw[k] for k in ("order", "first", "last"))
        self.assertEqual(order.shape, (128, 8))
        self.assertEqual(first.shape, (128, 6, 3, 32))
        self.assertEqual(last.shape, GRID)
        eq(np.count_nonzero(first, axis=-1), 7)
        total, recent = self.bank["totals"].transpose(1, 0, 2)
        old = np.where(total >= recent, 1, -1)
        latest = np.where(recent == 0, old, np.sign(recent))
        priority = np.lexsort(
            (self.bank["tie"], -np.abs(recent), old == latest), axis=-1
        )
        eq(order, priority[:, :8])
        for i, sites in enumerate(order):
            expected = np.zeros((6, 32), np.int8)
            expected[:, sites[:7]] = self.bank["truth"][i][:, sites[:7]]
            eq(first[i, :, 0], expected)
            expected[:, sites[self.raw["damage"][i]]] *= -1
            eq(first[i, :, 1], expected)
            eq(first[i, :, 2], expected)
            choices = {}
            for prefix, result in zip(
                first[i].reshape(-1, 32), last[i].reshape(-1, 4), strict=True
            ):
                eq(result, choices.setdefault(prefix.tobytes(), result))
        eq(last[:, :, 1], last[:, :, 2])

    def test_strict_and_loose_targets_against_all_partition_directions(self):
        last, order = self.raw["last"], self.raw["order"]
        for i, ranked in enumerate(order):
            initial = ranked[:7]
            total, recent = self.bank["totals"][i]
            old = np.where(total >= recent, 1, -1)
            latest = np.where(recent == 0, old, np.sign(recent))
            votes = self.raw["first"][i] * latest * (old != latest)
            strict, loose = _targets(
                votes[..., initial],
                np.where(initial < 16, 1, -1),
                np.where(self.raw["group"][i, initial], 1, -1),
            )
            eq(last[i, ..., 0], ranked[7])
            eq(last[i, ..., 1], ranked[np.where(strict == 7, 7, self.raw["random"][i])])
            eq(last[i, ..., 2], ranked[strict])
            eq(last[i, ..., 3], ranked[loose])
        repeated = last != order[:, None, None, None, 7]
        eq(repeated[..., 1], repeated[..., 2])
        strict = repeated[..., 2]
        self.assertTrue(strict.any())
        self.assertTrue((~strict & repeated[..., 3]).any())
        eq(last[..., 2][strict], last[..., 3][strict])
        eq(np.count_nonzero(self.raw["probe"], axis=-1), 8 - repeated.astype(int))

    def test_repeat_replaces_the_first_reply_only_at_its_own_address(self):
        order, last, first = (self.raw[k] for k in ("order", "last", "first"))
        bad = order[np.arange(128), self.raw["damage"]]
        truth = self.bank["truth"]
        probe, sign = self.raw["probe"], self.raw["sign"]
        for array in (probe, sign):
            self.assertEqual(array.shape, (*GRID, 32))
            self.assertEqual(array.dtype, np.int8)
        for condition, method in np.ndindex(3, 4):
            address = last[:, :, condition, method]
            prior = first[:, :, condition].copy()
            current = np.take_along_axis(truth, address[..., None], axis=-1)
            if condition:
                faulty = address == bad[:, None]
                if condition == 1:
                    previous = np.take_along_axis(prior, address[..., None], axis=-1)
                    faulty &= previous[..., 0] == 0
                current[faulty] *= -1
            np.put_along_axis(prior, address[..., None], current, axis=-1)
            eq(probe[:, :, condition, method], prior)
        eq(np.abs(sign), 1)
        eq(sign[probe != 0], probe[probe != 0])

    def test_audit_rejects_use_of_loose_rule_and_stale_reply(self):
        audit.check(self.bank, self.raw)
        last, order = self.raw["last"], self.raw["order"]
        loose_only = last[..., 2] != last[..., 3]
        i, world, cond = np.argwhere(loose_only)[0]
        wrong = last.copy()
        wrong[i, world, cond, 2] = last[i, world, cond, 3]
        with self.assertRaises(AssertionError):
            audit.check(self.bank, self.raw | {"last": wrong})
        damaged = order[np.arange(128), self.raw["damage"]]
        selected = last[:, :, 1, 2]
        corrected = (selected == damaged[:, None]) & (selected != order[:, None, 7])
        self.assertTrue(corrected.any())
        i, world = np.argwhere(corrected)[0]
        site = damaged[i]
        probe = self.raw["probe"].copy()
        stale = self.raw["first"][i, world, 1, site]
        self.assertEqual(probe[i, world, 1, 2, site], -stale)
        self.assertEqual(probe[i, world, 2, 2, site], stale)
        probe[i, world, 1, 2, site] = stale
        with self.assertRaises(AssertionError):
            audit.check(self.bank, self.raw | {"probe": probe})

    def test_same_observations_give_same_decisions_and_paired_reader_hits(self):
        hits = m.read(9358)["hits"]
        self.assertEqual(hits.shape, (*GRID, 2, 7))
        self.assertTrue(((0 <= hits) & (hits <= 512)).all())
        eq(hits[:, :, 1, 0], hits[:, :, 2, 0])
        eq(hits[..., 1], np.broadcast_to(hits[:, :, :1, :1, :, 1], hits[..., 1].shape))
        for a, b in combinations(range(4), 2):
            same = self.raw["last"][..., a] == self.raw["last"][..., b]
            for key in ("probe", "sign"):
                eq(self.raw[key][..., a, :][same], self.raw[key][..., b, :][same])
            eq(hits[..., a, :, :][same], hits[..., b, :, :][same])
        self.assertTrue(m.read(9359)["reproduced"])
