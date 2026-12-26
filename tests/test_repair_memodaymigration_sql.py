"""Synthetic-only tests for matched migrations and single-probe visibility."""

import sqlite3
import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaymigration_sql as sql

SEED = 150
eq = np.testing.assert_array_equal


class MigrationTest(unittest.TestCase):
    def test_replay_latent_draws_and_shared_history(self):
        rng = np.random.default_rng(SEED)
        changed = np.stack(
            [rng.permutation([0, 0, 0, 0, 1, 1, 1, 1]) for _ in range(8)]
        ).ravel()
        old = rng.integers(2, size=64)
        flip = rng.integers(2, size=8)
        independent = rng.integers(2, size=64)
        exceptions = rng.random(64) < 0.2
        errors = rng.random((64, 2)) < 0.2
        self.assertTrue((old.reshape(8, 8).sum(1) != 4).any())
        eq(changed.reshape(8, 8).sum(1), 4)
        switch = np.repeat(flip, 8)
        reference = None
        for regime, direction in enumerate((switch, switch ^ exceptions, independent)):
            truth = sql.labels(SEED, regime)
            self.assertEqual(set(truth), {"old", "source", "flip"})
            for value in truth.values():
                self.assertEqual(value.dtype, np.int64)
            eq(truth["old"], old)
            eq(truth["flip"], flip)
            eq(truth["source"], np.where(changed, old ^ direction, old))
            with sql.Service(SEED, regime) as service:
                h, version = service.history()
            self.assertEqual(h.shape, (64, 2, 3))
            self.assertEqual(h.dtype, np.int64)
            self.assertEqual(version.dtype, np.int64)
            eq(version, changed)
            eq(h[..., 2], np.where(old[:, None] != errors, h[..., 1], h[..., 0]))
            if reference is None:
                reference = h
            eq(h, reference)

    def test_all_pairs_are_new_and_corruption_is_local(self):
        reference = None
        for regime in range(3):
            source = sql.labels(SEED, regime)["source"]
            with sql.Service(SEED, regime) as service:
                h, _ = service.history()
                pairs = np.empty((64, 5, 2), dtype=np.int64)
                pairs[:, :2] = h[..., :2]
                for i, j in np.ndindex(64, 3):
                    clean = service.query(i, j, False)
                    noisy = service.query(np.int64(i), np.int64(j), np.bool_(True))
                    self.assertEqual(clean.shape, (3,))
                    self.assertEqual(clean.dtype, np.int64)
                    eq(noisy[:2], clean[:2])
                    self.assertEqual(clean[2], clean[source[i]])
                    self.assertEqual(noisy[2], clean[1 - source[i]])
                    pairs[i, j + 2] = clean[:2]
                eq(service.history()[0], h)
            self.assertTrue(np.isin(pairs, np.arange(8)).all())
            self.assertTrue((pairs[..., 0] != pairs[..., 1]).all())
            for row in pairs:
                self.assertEqual(len(set(map(tuple, row))), 5)
            if reference is None:
                reference = pairs
            eq(reference, pairs)

    def test_sealed_database_and_only_selected_probe_read(self):
        db = sqlite3.connect(":memory:")
        statements = []
        db.set_trace_callback(statements.append)
        with (
            patch.object(sql.sqlite3, "connect", return_value=db),
            patch.object(sql, "labels", side_effect=AssertionError("Unseen answers")),
            sql.Service(171, 1) as service,
        ):
            self.assertEqual(db.execute("PRAGMA query_only").fetchone(), (1,))
            with self.assertRaises(sqlite3.OperationalError):
                db.execute("UPDATE orders SET error=0")
            service.history()
            service.query(43, 2, True)
            selected = [s for s in statements if s.lstrip().startswith("SELECT")]
            self.assertEqual(len(selected), 3)
            self.assertEqual(selected[:2], [sql._HISTORY, sql._CHANGED])
            self.assertIn("WHERE policy = 43 AND step = 4", selected[2])
            self.assertFalse(hasattr(service, "labels"))
        with self.assertRaises(sqlite3.ProgrammingError):
            db.execute("SELECT 1")

    def test_bad_context_and_indices(self):
        for seed, regime in ((-1, 0), (3, -1), (3, 3), (True, 1), (0, 1.0)):
            for constructor in (sql.Service, sql.labels):
                with self.assertRaises((ValueError, TypeError)):
                    constructor(seed, regime)
        service = sql.Service(227, 2)
        with self.assertRaises(RuntimeError):
            service.history()
        with service:
            with self.assertRaises(RuntimeError), service:
                self.fail("Nested service")
            for i, j, b in (
                (64, 0, True),
                (-1, 1, False),
                (0, 3, True),
                (0, -1, False),
                (0, True, False),
                (5, 1, 1),
            ):
                with self.assertRaises((ValueError, TypeError)):
                    service.query(i, j, b)
        with self.assertRaises(RuntimeError):
            service.query(0, 0, False)
