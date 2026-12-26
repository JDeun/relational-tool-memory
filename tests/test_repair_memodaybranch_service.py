"""Alternate-seed checks of public evidence, private truth and SQL probe counts."""

import sqlite3
import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaybranch_service as service

_TOY = 2941


class BranchServiceTest(unittest.TestCase):
    def test_public_and_clean_order_geometry(self):
        x, y = service.inputs(_TOY), service.labels(_TOY)
        expected = {
            "histories": (64, 2, 3),
            "probe": (64, 3),
            "choice": (64,),
            "future": (64, 4, 2),
            "calls": (64,),
        }
        self.assertEqual(x.keys(), expected.keys())
        self.assertEqual(y.keys(), {"source", "target"})
        for key, shape in {**expected, "source": (64,), "target": (64, 4)}.items():
            field = x[key] if key in x else y[key]
            self.assertEqual(field.shape, shape)
            self.assertEqual(field.dtype, np.int64)
        source = y["source"]
        self.assertTrue(np.isin(source, [0, 1]).all())
        np.testing.assert_array_equal(source.reshape(8, 8).sum(axis=1), 4)
        self.assertTrue(
            (np.sort(x["future"].reshape(64, 8), axis=1) == np.arange(8)).all()
        )
        np.testing.assert_array_equal(
            y["target"],
            np.where(source[:, None], x["future"][..., 1], x["future"][..., 0]),
        )
        for key, value in service.inputs(_TOY).items():
            np.testing.assert_array_equal(value, x[key])
        self.assertFalse(
            np.array_equal(x["future"], service.inputs(_TOY + 1)["future"])
        )

    def test_disagreement_and_both_wrong(self):
        x, y = service.inputs(_TOY), service.labels(_TOY)
        h = x["histories"]
        for rows in (h, x["probe"][x["calls"] == 1]):
            self.assertTrue(((0 <= rows) & (rows < 8)).all())
            self.assertTrue((rows[..., 0] != rows[..., 1]).all())
            self.assertTrue(((rows[..., :2] == rows[..., 2:]).sum(axis=-1) == 1).all())
        implied = (h[..., 0] != h[..., 2]).astype(int)
        mismatch = implied[:, 0] != implied[:, 1]
        np.testing.assert_array_equal(x["calls"], mismatch)
        np.testing.assert_array_equal(x["probe"][~mismatch], -1)
        p = x["probe"][mismatch]
        np.testing.assert_array_equal(
            p[:, 2], p[np.arange(len(p)), y["source"][mismatch]]
        )
        np.testing.assert_array_equal(
            x["choice"], np.where(mismatch, y["source"], implied[:, 0])
        )
        errors = (implied != y["source"][:, None]).sum(axis=-1)
        self.assertEqual(set(errors), {0, 1, 2})
        np.testing.assert_array_equal(x["choice"] != y["source"], errors == 2)

    def test_public_sql_never_reads_future_outcomes(self):
        db = sqlite3.connect(":memory:")
        sql = []
        db.set_trace_callback(sql.append)
        with (
            patch.object(service.sqlite3, "connect", return_value=db),
            patch.object(service, "labels", side_effect=AssertionError),
        ):
            x = service.inputs(_TOY)
        selects = [" ".join(q.split()) for q in sql if q.lstrip().startswith("SELECT")]
        self.assertEqual(selects.pop(), service._OFFERS)
        expected = [(i, j) for i in range(64) for j in range(2 + x["calls"][i])]
        self.assertEqual(len(selects), 128 + int(x["calls"].sum()))
        for q, (notice, step) in zip(selects, expected, strict=True):
            self.assertTrue(q.endswith(f"WHERE policy = {notice} AND step = {step}"))

    def test_sealed_database_and_seed(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        service._install(db, _TOY)
        with self.assertRaises(sqlite3.OperationalError):
            db.execute("UPDATE policies SET source = 0")
        for fn in service.inputs, service.labels:
            for seed in (True, 1.0, None):
                with self.assertRaises(TypeError):
                    fn(seed)
