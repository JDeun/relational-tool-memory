"""Synthetic checks of public SQLite queries and private paired interventions."""

import sqlite3
import unittest
from unittest.mock import patch

import numpy as np
from rtm_repair_memomatrix_data import public, simulate


def traced(function, *args, change=False):
    sql = []
    connect = sqlite3.connect

    def observe(path):
        if path != ":memory:":
            raise AssertionError("Only a local in-memory service is expected")
        db = connect(path)
        db.set_trace_callback(sql.append)
        if change:
            db.row_factory = lambda _, row: ((row[0] + 1) % 4,)
        return db

    with patch("rtm_repair_memomatrix_data.sqlite3.connect", side_effect=observe):
        output = function(*args)
    queries = [s for s in sql if s.lstrip().upper().startswith("SELECT")]
    return output, queries, sql


class TestMatrixData(unittest.TestCase):
    def test_matched_profiles_and_interventions(self):
        n = 267
        z = simulate(918, n, True)
        self.assertEqual(set(z), {"a", "h", "b", "d", "y", "retain"})
        for key, shape in (
            ("a", (n, 4, 8)),
            ("h", (n, 8)),
            ("b", (n,)),
            ("d", (n, 4)),
            ("retain", (n, 4, 8)),
            ("y", (n, 4, 8)),
        ):
            self.assertEqual(z[key].shape, shape)
            self.assertEqual(z[key].dtype, np.int64)
            self.assertTrue(np.isin(z[key], np.arange(4)).all())
        np.testing.assert_array_equal(z["d"][:, 0], z["b"])
        np.testing.assert_array_equal(z["d"][:, 1], z["b"])
        np.testing.assert_array_equal(z["d"][:, 2], z["d"][:, 3])
        self.assertTrue((z["d"][:, 2] != z["b"]).all())
        np.testing.assert_array_equal(z["retain"][:, ::2], 0)
        np.testing.assert_array_equal(z["retain"][:, 1::2], 1)
        i = np.arange(n)
        prior = z["a"][i, z["b"]]
        now = z["a"][i, z["d"][:, 2]]
        np.testing.assert_array_equal(z["y"][:, 0], prior)
        np.testing.assert_array_equal(z["y"][:, 1], z["h"])
        np.testing.assert_array_equal(z["y"][:, 2], now)
        np.testing.assert_array_equal(
            z["y"][:, 3], np.where(z["h"] == prior, now, z["h"])
        )

    def test_training_draws_and_day_values(self):
        n = 4096
        z = simulate(771, n, False)
        self.assertEqual(z["d"].shape, (n, 1))
        self.assertEqual(z["retain"].shape, (n, 1, 8))
        self.assertEqual(z["y"].shape, (n, 1, 8))
        rows = np.arange(n)
        old = z["a"][rows, z["b"]]
        current = z["a"][rows, z["d"][:, 0]]
        offset = (z["h"] - old) % 4
        changed = (z["d"][:, 0] - z["b"]) % 4
        np.testing.assert_allclose(
            np.bincount(offset.ravel()) / (8 * n),
            [0.75, 1 / 12, 1 / 12, 1 / 12],
            atol=0.015,
        )
        np.testing.assert_allclose(
            np.bincount(changed) / n, [0.5, 1 / 6, 1 / 6, 1 / 6], atol=0.03
        )
        for values in (z["a"], z["b"]):
            np.testing.assert_allclose(
                np.bincount(values.ravel()) / values.size, 0.25, atol=0.03
            )
        retain = z["retain"][:, 0]
        self.assertTrue(np.isin(retain, [0, 1]).all())
        np.testing.assert_allclose(retain.mean(0), 0.5, atol=0.03)
        self.assertLess(np.max(np.abs(np.corrcoef(retain.T) - np.eye(8))), 0.08)
        expected = np.where((offset != 0) & (retain == 1), z["h"], current)
        np.testing.assert_array_equal(z["y"][:, 0], expected)

    def test_public_path_has_no_current_account(self):
        (a, h), queries, sql = traced(public, 40, 19)
        self.assertEqual(len(queries), 40)
        self.assertFalse(any("current_account" in s.lower() for s in sql))
        self.assertEqual(len(set(queries)), 40)
        for matched, count in ((True, 72), (False, 48)):
            grade, all_queries, _ = traced(simulate, 40, 19, matched)
            self.assertEqual(len(all_queries), count)
            self.assertEqual(all_queries[:40], queries)
            np.testing.assert_array_equal(grade["a"], a)
            np.testing.assert_array_equal(grade["h"], h)
            again = simulate(40, 19, matched)
            for key, value in grade.items():
                np.testing.assert_array_equal(again[key], value)

    def test_sqlite_rows_are_the_returned_observations(self):
        ordinary = simulate(12, 7, True)
        altered, _, _ = traced(simulate, 12, 7, True, change=True)
        for name in ("a", "h", "y"):
            np.testing.assert_array_equal(altered[name], (ordinary[name] + 1) % 4)
        for name in ("b", "d", "retain"):
            np.testing.assert_array_equal(altered[name], ordinary[name])

    def test_shape_at_single_store(self):
        a, h = public(0, 1)
        self.assertEqual(a.shape, (1, 4, 8))
        self.assertEqual(h.shape, (1, 8))
        with self.assertRaises(TypeError):
            simulate(1, 2, "yes")
