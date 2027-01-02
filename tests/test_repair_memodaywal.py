"""Synthetic single-cut policies, temporary WAL snapshots and noisy replies."""

import unittest
from itertools import product

import numpy as np
import rtm_repair_memodaywal_bound as bound
import rtm_repair_memodaywal_route as route
from rtm_repair_memodaywal_service import Service

eq = np.testing.assert_array_equal


class WalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(41)
        cls.codes = rng.permutation(64).reshape(32, 2)
        cls.old = np.arange(32) % 2
        # Site zero is closer to the left end, so the farthest site is on the right.
        cls.hidden = np.insert(rng.permutation(np.arange(1, 32)), 5, 0)
        rank = np.argsort(cls.hidden)
        cls.patterns = np.asarray(
            [bit ^ (rank >= cut) for bit, cut in product((0, 1), range(1, 33))]
        )
        history = cls.patterns[:31] ^ rng.integers(2, size=(31, 1))
        cls.history = rng.permutation(history)

    def test_discovery_up_to_reversal_and_nonmetric_history(self):
        eq(route.discover(self.history), self.hidden[::-1])
        eq(route.discover(1 - self.history[::-1]), self.hidden[::-1])
        # Keep all distances from either endpoint intact while changing an
        # interior distance. A sort by endpoint distance alone misses this.
        history = np.arange(32) >= np.arange(1, 32)[:, None]
        history[[0, 2], 1] = [0, 1]
        with self.assertRaises(ValueError):
            route.discover(history)

    def test_pinned_and_current_readers_across_commits(self):
        sites = [31, 0, 12, 0, 5, 31]
        with Service(self.codes, self.old) as db:
            with self.assertRaises(RuntimeError):
                db.observe(sites)
            for changes in (self.patterns[9], self.patterns[41], np.zeros(32, int)):
                db.stage(changes)
                eq(db.observe(sites), 1 - self.old[sites])
                eq(db.observe(sites, fresh=True), (self.old ^ changes)[sites])
                eq(db.observe(sites), 1 - self.old[sites])
                self.assertEqual(db.observe([]), [])
            with self.assertRaises(ValueError):
                db.observe([32], fresh=True)
        with self.assertRaises(RuntimeError):
            db.observe(sites)

    def run_arm(self, db, order, change, arm):
        calls = []

        def probe(sites):
            calls.append(list(sites))
            actions = db.observe(sites, fresh=arm != 3)
            return (self.old[sites] ^ actions).tolist()

        decision, log = route.inspect(order, probe, arm)
        counts = [3, 3, 2] if arm in (0, 3) else [4, 4]
        self.assertEqual([len(c) for c in calls], counts)
        sites = [site for batch in calls for site in batch]
        self.assertEqual(len(set(sites)), 8)
        eq(log[:, 0], sites)
        eq(log[:, 1], np.ones(8, int) if arm == 3 else change[sites])
        eq(log[:, 2], np.repeat(np.arange(1, len(counts) + 1), counts))
        eq(decision[sites], log[:, 1])
        if arm in (0, 3):
            eq(calls[0], order[[0, 11, 22]])
        if arm in (2, 4):
            eq(sites, order[::4])
        if arm == 4:
            self.assertFalse(decision[np.setdiff1d(order, sites)].any())
        return decision, log

    def test_all_patterns_and_exact_limits(self):
        order = route.discover(self.history)
        limits = bound.bounds()
        eq(limits["first"], [0, 8, 16, 24])
        errors = np.empty((64, 5), int)
        transcripts = set()
        with Service(self.codes, self.old) as db:
            for i, change in enumerate(self.patterns):
                db.stage(change)
                for arm in range(5):
                    decision, log = self.run_arm(db, order, change, arm)
                    errors[i, arm] = np.count_nonzero(decision != change)
                    if arm == 1:
                        eq(log[:4, 0], order[limits["first"]])
                        transcripts.add(tuple(log[:, 1]))
                    if arm == 3:
                        eq(decision, np.ones(32, int))
        eq(errors.mean(0), [0, 3 / 8, 1, 16, 12])
        self.assertEqual(errors[:, 1].max(), 1)
        self.assertEqual(limits["three"], errors[:, 0].mean())
        self.assertEqual(limits["two"], errors[:, 1].mean())
        self.assertEqual(limits["paths"], len(transcripts))
        self.assertEqual(len(transcripts), 40)
        self.assertEqual(limits["serial"], 6)

    def test_isolated_observation_overrides_majority_and_ties_keep_past(self):
        change = np.zeros(32, int)
        change[8] = 1
        decision, _ = route.inspect(
            np.arange(32), lambda sites: change[sites].tolist(), 2
        )
        # Four optimal cuts at 29..32. Rank 30 ties, 31 changes, and all
        # four candidates disagree with the observation at rank 8.
        eq(np.flatnonzero(decision), [8, 31])

    def test_conflicting_replies_and_future_independence(self):
        order = self.hidden
        dispatch = {}
        for replies in product((0, 1), repeat=8):
            observed = []

            def probe(sites, replies=replies, observed=observed):
                prefix = replies[: len(observed)]
                self.assertEqual(dispatch.setdefault(prefix, sites), sites)
                if prefix == (0, 1, 0):
                    # The first-bit-zero minima cover cuts 1..11 and 23..32.
                    eq(sites, order[[8, 16, 24]])
                observed.extend(sites)
                return list(replies[len(prefix) : len(observed)])

            decision, log = route.inspect(order, probe, 0)
            self.assertEqual(len(set(observed)), 8)
            eq(log[:, 1], replies)
            loss = np.count_nonzero(self.patterns[:, observed] != replies, axis=1)
            winners = self.patterns[loss == loss.min()]
            vote = (winners.mean(0) > 0.5).astype(int)
            vote[observed] = replies
            eq(decision, vote)
