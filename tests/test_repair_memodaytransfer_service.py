"""Alternative seeds only. Verify locker releases and budgeted SQL interventions."""

import sqlite3
import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaytransfer_service as service

_WORLD, _TIES = 304, 971


class LockerServiceTest(unittest.TestCase):
    def test_geometry_and_version_change(self):
        x, y = service.inputs(_WORLD, _TIES), service.labels(_WORLD)
        shapes = {
            "histories": (64, 2, 3),
            "changed": (64,),
            "future": (64, 4, 2),
            "probe": (3, 64, 3),
            "calls": (3, 64),
            "choice": (3, 64),
        }
        self.assertEqual(x.keys(), shapes.keys())
        self.assertEqual(y.keys(), {"source", "target", "old"})
        for k, shape in {
            **shapes,
            "source": (64,),
            "target": (64, 4),
            "old": (64,),
        }.items():
            field = x[k] if k in x else y[k]
            self.assertEqual(field.shape, shape)
            self.assertEqual(field.dtype, np.int64)
        changed = x["changed"] == 1
        for a in (x["changed"], y["old"]):
            self.assertTrue(np.isin(a, [0, 1]).all())
            np.testing.assert_array_equal(a.reshape(8, 8).sum(axis=1), 4)
        flipped = y["old"] != y["source"]
        self.assertFalse(flipped[~changed].any())
        self.assertEqual(set(flipped[changed]), {True, False})
        h = x["histories"]
        p = x["probe"][x["calls"] == 1]
        for pairs in (h, p, x["future"]):
            self.assertTrue(((0 <= pairs) & (pairs < 8)).all())
            self.assertTrue((pairs[..., 0] != pairs[..., 1]).all())
        self.assertTrue(((h[..., :2] == h[..., 2:]).sum(-1) == 1).all())
        # Future orders can reuse the same number across different pairs.
        self.assertTrue(any(len(set(row)) < 8 for row in x["future"].reshape(64, 8)))
        expected = np.where(
            y["source"][:, None], x["future"][..., 1], x["future"][..., 0]
        )
        np.testing.assert_array_equal(y["target"], expected)

    def test_shared_tiebreak_and_choice(self):
        x, y = service.inputs(_WORLD, _TIES), service.labels(_WORLD)
        h = x["histories"]
        bit = h[..., 2] != h[..., 0]
        disagree = bit[:, 0] != bit[:, 1]
        priority = [np.logical_or(x["changed"], disagree), disagree, np.zeros(64, bool)]
        rng = np.random.default_rng(_TIES)
        for start in range(0, 64, 8):
            indices = rng.permutation(np.arange(start, start + 8)).tolist()
            for arm in range(3):
                chosen = sorted(indices, key=lambda j: not priority[arm][j])[:3]
                actual = np.flatnonzero(x["calls"][arm, start : start + 8]) + start
                np.testing.assert_array_equal(actual, np.sort(chosen))
        calls = x["calls"].astype(bool)
        np.testing.assert_array_equal(x["calls"].reshape(3, 8, 8).sum(-1), 3)
        np.testing.assert_array_equal(x["probe"][~calls], -1)
        np.testing.assert_array_equal(
            x["choice"], np.where(calls, y["source"], bit[:, 0])
        )
        for policy in np.flatnonzero(calls.any(axis=0)):
            rows = x["probe"][calls[:, policy], policy]
            self.assertTrue((rows == rows[:1]).all())
            self.assertTrue((rows[:, 2] == rows[:, y["source"][policy]]).all())

    def test_equal_priority_for_changed_and_disagree(self):
        order = np.random.default_rng(_TIES).permutation(8)
        changed = np.zeros(64, dtype=np.int64)
        disagree = np.zeros(64, dtype=bool)
        changed[order[[0, 3, 4, 5]]] = 1
        disagree[order[[1, 2, 3]]] = True
        calls = service._select(changed, disagree, _TIES)
        # The fourth candidate has both flags, but cannot leapfrog the first three.
        np.testing.assert_array_equal(np.flatnonzero(calls[0, :8]), np.sort(order[:3]))
        np.testing.assert_array_equal(np.flatnonzero(calls[1, :8]), np.sort(order[1:4]))

    def test_private_labels_and_sql_query_budget(self):
        db = sqlite3.connect(":memory:")
        queries = []
        db.set_trace_callback(queries.append)
        with (
            patch.object(service.sqlite3, "connect", return_value=db),
            patch.object(service, "labels", side_effect=AssertionError),
        ):
            x = service.inputs(_WORLD, _TIES)
        selected = [
            " ".join(q.split()) for q in queries if q.lstrip().startswith("SELECT")
        ]
        self.assertEqual(len(selected), 3 + 3 * 8 * 3)
        self.assertEqual(selected[-1], service._FUTURE)
        sql = " ".join(service._PROBE.split())
        self.assertEqual(
            selected[2:-1],
            [sql.replace("?", str(j)) for _, j in np.argwhere(x["calls"])],
        )
        other = service.inputs(_WORLD, _TIES + 1)
        for key in ("histories", "future", "changed"):
            np.testing.assert_array_equal(x[key], other[key])
        self.assertFalse(np.array_equal(x["calls"], other["calls"]))

    def test_seed_types(self):
        for bad in (True, None, 1.0):
            with self.assertRaises(TypeError):
                service.inputs(_WORLD, bad)
            with self.assertRaises(TypeError):
                service.inputs(bad, _TIES)
            with self.assertRaises(TypeError):
                service.labels(bad)
