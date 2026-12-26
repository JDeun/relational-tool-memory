"""Synthetic disputed receipts, sealed SQL and counterfactual probes."""

import sqlite3
import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaypriority_sql as sql

eq = np.testing.assert_array_equal
SEED = 431


class PrioritySQLTest(unittest.TestCase):
    def test_fair_preference_disagreement_and_matched_regimes(self):
        rng = np.random.default_rng(SEED)
        source = rng.integers(2, size=64)
        first_preferred = np.repeat(rng.integers(2, size=8), 8)
        u = rng.random(64)
        self.assertEqual(set(first_preferred), {0, 1})
        votes = []
        for regime, rate in enumerate((0.90, 0.70, 0.50)):
            target = sql.labels(SEED, regime)
            eq(target, source, strict=True)
            with sql.Service(SEED, regime) as service:
                history = service.history()
            self.assertEqual(history.dtype, np.int64)
            self.assertEqual(history.shape, (64, 2, 3))
            chosen = history[..., 2] == history[..., 1]
            eq(history[..., 2], np.where(chosen, history[..., 1], history[..., 0]))
            eq(chosen[:, 0], ~chosen[:, 1])
            position_correct = np.where(u < rate, first_preferred, 1 - first_preferred)
            eq(chosen[:, 0] == source, position_correct)
            votes.append(chosen[:, 0])
        eq(votes[0] != votes[1], (0.7 <= u) & (u < 0.9))
        eq(votes[1] != votes[2], (0.5 <= u) & (u < 0.7))

    def test_clean_noisy_and_shared_offers(self):
        source = sql.labels(SEED, 0)
        expected = None
        for regime in range(3):
            with sql.Service(SEED, regime) as service:
                history = service.history()
                pairs = np.empty((64, 5, 2), dtype=np.int64)
                pairs[:, :2] = history[..., :2]
                for policy, attempt in np.ndindex(64, 3):
                    clean = service.query(policy, attempt, False)
                    flip = service.query(
                        np.int64(policy), np.int64(attempt), np.bool_(True)
                    )
                    self.assertEqual(clean.dtype, np.int64)
                    self.assertEqual(clean.shape, (3,))
                    self.assertEqual(clean[2], clean[source[policy]])
                    self.assertEqual(flip[2], clean[1 - source[policy]])
                    eq(clean[:2], flip[:2])
                    pairs[policy, 2 + attempt] = clean[:2]
                eq(service.history(), history)
            self.assertTrue(((pairs >= 0) & (pairs < 8)).all())
            self.assertTrue((pairs[..., 0] != pairs[..., 1]).all())
            for row in pairs:
                self.assertEqual(len(set(map(tuple, row))), 5)
            if expected is None:
                expected = pairs
            eq(pairs, expected)

    def test_read_only_and_reproducible(self):
        service = sql.Service(SEED, 1)
        with self.assertRaises(RuntimeError):
            service.history()
        with (
            patch.object(sql, "labels", side_effect=AssertionError("Label leak")),
            service,
        ):
            original = service.history()
            db = service._connection()
            self.assertEqual(db.execute("PRAGMA query_only").fetchone(), (1,))
            with self.assertRaises(sqlite3.OperationalError):
                db.execute("UPDATE policies SET source=0")
            with self.assertRaises(sqlite3.OperationalError):
                db.execute("DELETE FROM orders")
            with self.assertRaises(RuntimeError):
                service.__enter__()
            noisy = service.query(12, 1, True)
        with self.assertRaises(sqlite3.ProgrammingError):
            db.execute("SELECT 1")
        with self.assertRaises(RuntimeError):
            service.query(12, 1, False)
        with service:
            eq(service.history(), original)
            eq(service.query(12, 1, True), noisy)

    def test_invalid_arguments(self):
        for init in (sql.Service, sql.labels):
            for args in ((-1, 0), (74, 3), (23, -1)):
                with self.assertRaises(ValueError):
                    init(*args)
            for args in ((True, 0), (17, 0.0)):
                with self.assertRaises(TypeError):
                    init(*args)
        with sql.Service(44, 2) as service:
            for args in ((-1, 0), (64, 0), (1, 3), (1, -1)):
                with self.assertRaises(ValueError):
                    service.query(*args, False)
            for args in ((0, 0, 1), (1.0, 2, True), (2, False, False)):
                with self.assertRaises(TypeError):
                    service.query(*args)
