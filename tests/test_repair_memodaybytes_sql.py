"""Synthetic tests for committed updates of both archives and recheck rows."""

import sqlite3
import unittest

import numpy as np
from rtm_repair_memodaybytes_sql import Front
from rtm_repair_memodaydefer_front import Front as Original


def _fixture():
    rng = np.random.default_rng(129)
    flags = rng.integers(2, size=(2, 256, 32, 2))
    offers = (rng.integers(8, size=(2, 256, 32, 1)) + [0, 3]) % 8
    received = np.where(
        rng.integers(2, size=flags.shape[:-1]), offers[..., 0], offers[..., 1]
    )
    checked = np.full((256, 32), -1, dtype=np.int64)
    checked[:, ::4] = offers[0, :, ::4].sum(axis=-1) - received[0, :, ::4]
    checked[:, 2::4] = received[0, :, 2::4]
    public = {"test": [str(i) for i in range(256)]}
    ep = {
        "base": np.zeros((32, 2), dtype=np.int64),
        "newProbe": np.tile([[1, 0], [0, 1]], (16, 1)),
        "current": np.tile([[0, 0], [0, 1], [1, 0], [1, 1]], (32, 1, 1)),
        "dates": np.tile([6, 1], (32, 1)),
        "flags": flags,
        "offers": offers,
        "received": received,
        "checked": checked,
        "coupled": rng.random((256, 32)) < 0.5,
    }
    return public, ep


class CommittedReceiptsTest(unittest.TestCase):
    def test_commits_match_virtual_correction(self):
        public, ep = _fixture()
        ids = np.arange(256)
        orders = 4 * (ids % 32)
        with Original(public, ep) as baseline, Front(public, ep) as worker:
            updates = []
            worker.db.set_trace_callback(updates.append)
            before = worker.db.total_changes
            for damaged in (True, False):
                updates.clear()
                count = worker.set_damage(ids, orders + int(damaged), damaged)
                self.assertIs(type(count), int)
                self.assertEqual(count, 640)
                self.assertEqual(worker.db.total_changes - before, count)
                before += count
                self.assertFalse(worker.db.in_transaction)
                self.assertEqual(
                    worker.db.execute("PRAGMA query_only").fetchone(), (1,)
                )
                self.assertEqual(updates.count("COMMIT"), 1)
                self.assertEqual(sum(q.startswith("UPDATE") for q in updates), count)
                for s in range(4):
                    expected = baseline.fetch(ids, orders + s, damaged=damaged)
                    actual = worker.fetch(ids, orders + s)
                    self.assertEqual(actual[0], expected[0])
                    np.testing.assert_array_equal(actual[1:], expected[1:])
                # Another account on the same notice remains isolated.
                other = (orders + 4) % 128
                np.testing.assert_array_equal(
                    worker.fetch(ids, other)[1], baseline.fetch(ids, other)[1]
                )
                self.assertEqual(worker.calls, baseline.calls)
                self.assertEqual(worker.rechecks, baseline.rechecks)

    def test_frozen_source_and_transition_guards(self):
        public, ep = _fixture()
        with Front(public, ep) as worker:
            clean = worker.fetch([3], [0])[1]
            for value in ep.values():
                value.fill(0)
            for ids, orders, flag in (
                ([3], [0], False),
                ([3, 3], [0, 1], True),
                ([3], [], True),
                ([256], [0], True),
                ([3], [128], True),
                ([3], [0], 1),
            ):
                with self.assertRaises(ValueError):
                    worker.set_damage(ids, orders, flag)
            self.assertEqual(worker.set_damage([], [], True), 0)
            self.assertEqual(worker.set_damage([3], [0], True), 3)
            np.testing.assert_array_equal(worker.fetch([3], [0])[1], -clean)
            with self.assertRaises(ValueError):
                worker.set_damage([3], [2], True)
            self.assertEqual(worker.set_damage([3], [3], False), 3)
            np.testing.assert_array_equal(worker.fetch([3], [0])[1], clean)
            for flag in (False, True):
                with self.assertRaises(ValueError):
                    worker.set_damage([3], [3], flag)
            self.assertEqual(worker.set_damage([3], [4], True), 2)
            self.assertEqual(worker.set_damage([3], [4], False), 2)

    def test_rollback_and_retry_after_second_table_failure(self):
        public, ep = _fixture()
        with Front(public, ep) as worker:
            clean = worker.fetch([0, 1], [0, 4])[1]

            def reject_second(action, table, column, db, trigger):
                if action == sqlite3.SQLITE_UPDATE and table == "second_receipt":
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK

            worker.db.set_authorizer(reject_second)
            with self.assertRaises(sqlite3.DatabaseError):
                worker.set_damage([0, 1], [0, 4], True)
            worker.db.set_authorizer(None)
            self.assertFalse(worker.db.in_transaction)
            self.assertEqual(worker.db.execute("PRAGMA query_only").fetchone(), (1,))
            np.testing.assert_array_equal(worker.fetch([0, 1], [0, 4])[1], clean)
            self.assertEqual(worker.set_damage([0, 1], [0, 4], True), 5)
            self.assertEqual(worker.set_damage([0, 1], [0, 4], False), 5)
            np.testing.assert_array_equal(worker.fetch([0, 1], [0, 4])[1], clean)
