"""Twin worlds can only be distinguished after selected monitor checks."""

import sqlite3
import unittest

import numpy as np
import rtm_repair_memodaytwincause_sql as sql


class TwinSQLTest(unittest.TestCase):
    def test_twin_reports_and_indexed_sql_probes(self):
        hidden = sql.generate(13, 47, 0.55, 0.05)
        rng = np.random.default_rng(47)
        history = rng.integers(2, size=(13, 8, 8), dtype=np.int64)
        u = rng.random((13, 8)) < 0.55
        v = rng.random((13, 8)) < 0.05
        noise = rng.random((13, 8)) < 0.10
        self.assertTrue(noise.any())
        eq = np.testing.assert_array_equal
        eq(hidden["s"], np.stack([u, v]).astype(np.int64), strict=True)
        eq(hidden["b"], np.stack([v, u]).astype(np.int64), strict=True)
        eq(hidden["noise"], noise)
        ids = np.stack([rng.permutation(8)[:2] for _ in range(13)])
        with sql.Service(hidden) as service:
            old, report = service.observe()
            eq(old, history, strict=True)
            truth = service.truth()
            eq(truth, old ^ hidden["s"][..., None], strict=True)
            for twin in range(2):
                eq(report, truth[twin] ^ hidden["b"][twin, ..., None], strict=True)
            traced = []
            service._connection().set_trace_callback(traced.append)
            observed = service.check(ids)
            self.assertEqual(len(traced), 26)
            for row, address in zip(
                traced, (ids + np.arange(13)[:, None] * 8).ravel(), strict=True
            ):
                self.assertTrue(row.endswith(f"WHERE address = {address}"))
            selected = np.take_along_axis(hidden["b"] ^ noise, ids[None], axis=2)
            eq(observed, selected, strict=True)
            eq(service.check(ids[:, ::-1]), observed[..., ::-1])
            eq(service.observe()[0], history)

    def test_unqueried_changes_are_hidden(self):
        hidden = sql.generate(2, 44, 1, 0)
        ids = np.array([[7, 0], [7, 0]], dtype=np.uint64)
        with sql.Service(hidden) as db:
            obs = db.observe()
            responses = db.check(ids)
            labels = db.truth()
        for field in ("s", "b"):
            hidden[field][:, :, 1:7] ^= 1
        hidden["noise"][:, 1:7] ^= True
        with sql.Service(hidden) as db:
            np.testing.assert_array_equal(obs, db.observe())
            np.testing.assert_array_equal(responses, db.check(ids))
            self.assertEqual(np.count_nonzero(labels != db.truth()), 2 * 2 * 6 * 8)

    def test_sealed_and_closed(self):
        db = sql.Service(sql.generate(1, 3, 0.3, 0.3))
        with self.assertRaises(RuntimeError):
            db.observe()
        with db:
            cx = db._connection()
            self.assertEqual(cx.execute("PRAGMA query_only").fetchone(), (1,))
            with self.assertRaises(sqlite3.OperationalError):
                cx.execute("DELETE FROM bank")
            with self.assertRaises(RuntimeError):
                db.__enter__()
        with self.assertRaises(sqlite3.ProgrammingError):
            cx.execute("SELECT 1")
        with self.assertRaises(RuntimeError):
            db.check([[1, 2]])
        with self.assertRaises(RuntimeError):
            db.truth()

    def test_invalid_inputs(self):
        with sql.Service(sql.generate(1, 3, 0.6, 0.1)) as db:
            for ids in ([0, 1], [[0, 0]], [[0, 8]], [[-1, 0]], [[1, 2, 3]]):
                with self.assertRaises(ValueError):
                    db.check(ids)
            for ids in ([[True, False]], [[1.0, 2.0]]):
                with self.assertRaises(TypeError):
                    db.check(ids)
        for args in ((0, 2, 1, 0), (1, 2, 1, -1), (1, 2, 1.1, 0)):
            with self.assertRaises(ValueError):
                sql.generate(*args)
        hidden = sql.generate(2, 30, 0.6, 0.1)
        hidden["b"][0, 0, 0] ^= 1
        with self.assertRaises(ValueError), sql.Service(hidden):
            pass
