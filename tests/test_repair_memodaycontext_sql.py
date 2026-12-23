"""Small synthetic delivery episodes with no hidden supplier outputs."""

import sqlite3
import unittest
from itertools import product
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaycontext_sql as sql


class DayContextSQLTest(unittest.TestCase):
    def test_profiles_and_all_four_possible_reply_pairs(self):
        d = sql.generate(925, 32)
        shapes = {
            "offers": (32, 4, 8),
            "archive": (32, 8),
            "sku": (32,),
            "observed": (32, 2),
            "changed": (32, 2),
        }
        self.assertEqual(set(d), set(shapes))
        for k, shape in shapes.items():
            self.assertEqual(d[k].shape, shape)
            self.assertEqual(d[k].dtype, np.int64)
            self.assertTrue(((0 <= d[k]) & (d[k] < 8)).all())
        self.assertEqual(set(d["sku"]), {4, 5, 6, 7})
        for i, offers in enumerate(d["offers"]):
            a, b = (set(col) for col in offers[:, :2].T)
            self.assertEqual((len(a), len(b)), (2, 2))
            self.assertEqual(set(map(tuple, offers[:, :2])), set(product(a, b)))
            for col in offers[:, 2:].T:
                self.assertEqual(len(set(col)), 4)
            remaining = [j for j in range(8) if j != d["sku"][i]]
            old = (offers[:, remaining] == d["archive"][i, remaining]).all(1)
            self.assertEqual(old.sum(), 1)
            self.assertNotIn(d["archive"][i, d["sku"][i]], offers[:, d["sku"][i]])
        # A stable supplier and a changed one are both possible.
        same = (d["observed"] == d["archive"][:, :2]).all(1)
        self.assertTrue(same.any() and not same.all())
        limited = {k: d[k] for k in ("offers", "archive", "sku")}
        for provider in range(4):
            replies = d["offers"][:, provider, :2]
            match = d["offers"][:, :, :2] == replies[:, None, :]
            np.testing.assert_array_equal(match.sum(1), 2)
            np.testing.assert_array_equal(match.all(2).sum(1), 1)
            days = sql.candidates(limited, replies)
            self.assertEqual(days.dtype, np.int64)
            np.testing.assert_array_equal(
                days[:, 0], d["archive"][np.arange(32), d["sku"]]
            )
            np.testing.assert_array_equal(
                days[:, 1], d["offers"][np.arange(32), provider, d["sku"]]
            )

    def test_corruption_is_reversible(self):
        d = sql.generate(925, 32)
        again = sql.generate(925, 32)
        for k, v in d.items():
            np.testing.assert_array_equal(v, again[k])
        self.assertFalse(np.array_equal(d["offers"], sql.generate(926, 32)["offers"]))
        altered = d["changed"] != d["observed"]
        np.testing.assert_array_equal(altered.sum(1), 1)
        self.assertTrue(altered.any(0).all())
        before = sql.candidates(d, d["observed"])
        changed = sql.candidates(d, d["changed"])
        after = sql.candidates(d, d["observed"])
        np.testing.assert_array_equal(before[:, 0], changed[:, 0])
        self.assertTrue((before[:, 1] != changed[:, 1]).all())
        np.testing.assert_array_equal(after, before)

    def test_read_budget_and_closure(self):
        db = sqlite3.connect(":memory:")
        statements = []
        db.set_trace_callback(statements.append)
        with patch.object(sql.sqlite3, "connect", return_value=db) as opened:
            sql.generate(431, 5)
        opened.assert_called_once_with(":memory:")
        queries = [q.strip() for q in statements if q.strip().startswith("SELECT")]
        self.assertEqual(len(queries), 10)
        self.assertLess(
            statements.index("PRAGMA query_only = ON"),
            next(i for i, q in enumerate(statements) if q.strip().startswith("SELECT")),
        )
        for i, q in enumerate(queries):
            self.assertTrue(q.endswith(f"WHERE account = {i // 2} AND sku = {i % 2}"))
        with self.assertRaises(sqlite3.ProgrammingError):
            db.execute("SELECT 1")

    def test_close_after_sql_error(self):
        db = sqlite3.connect(":memory:")
        db.set_authorizer(
            lambda op, *_: (
                sqlite3.SQLITE_DENY
                if op == sqlite3.SQLITE_SELECT
                else sqlite3.SQLITE_OK
            )
        )
        with (
            patch.object(sql.sqlite3, "connect", return_value=db),
            self.assertRaises(sqlite3.DatabaseError),
        ):
            sql.generate(12, 1)
        with self.assertRaises(sqlite3.ProgrammingError):
            db.execute("SELECT 1")

    def test_invalid_diagnostics_and_corrupted_tables(self):
        d = sql.generate(4, 4)
        invalid = d["observed"].copy()
        invalid[0, 0] = next(x for x in range(8) if x not in d["offers"][0, :, 0])
        for replies in (
            invalid,
            d["observed"][:, 0],
            d["observed"].astype(float),
            np.full((4, 2), 8),
        ):
            with self.assertRaises(ValueError):
                sql.candidates(d, replies)
        for key in ("offers", "archive", "sku"):
            changed = d[key].copy()
            if key == "offers":
                changed[0, 0, :2] = changed[0, 1, :2]
            elif key == "archive":
                changed[0, d["sku"][0]] = d["offers"][0, 0, d["sku"][0]]
            else:
                changed[0] = 2
            with self.assertRaises(ValueError):
                sql.candidates({**d, key: changed}, d["observed"])
        for count in (0, -1):
            with self.assertRaises(ValueError):
                sql.generate(3, count)
        with self.assertRaises(TypeError):
            sql.generate(0, True)
