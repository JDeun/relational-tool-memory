"""Paired observational equivalence, cache-only access and SQL transaction checks."""

import sqlite3
import unittest

import numpy as np
import rtm_repair_memodaymirrorprobe_data as m
from rtm_repair_memodaymirrorprobe_measure import REPAIR, create, provision, read_cache


class MirrorProbe(unittest.TestCase):
    def test_physical_intervention(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        create(db)
        route = np.arange(64).reshape(32, 2)
        totals = np.stack([-np.ones(32, int), np.ones(32, int)])
        masks = np.tile(np.arange(32) % 2 == 0, (2, 1))

        def read(arm):
            calls = []
            db.set_trace_callback(calls.append)
            try:
                out = read_cache(db, route, totals, np.arange(32), masks, arm, 0)
            finally:
                db.set_trace_callback(None)
            self.assertEqual(len(calls), 2)
            self.assertTrue(all("cache" in q and "records" not in q for q in calls))
            return out

        tables = []
        for cause in range(3):
            provision(db, route, np.ones(32, np.int8), 1, cause)
            tables.append(
                db.execute("SELECT * FROM cache ORDER BY site,code").fetchall()
            )
            first, site, code, _bit, sign = read(2)
            self.assertEqual((site, code), (1, 0))
            self.assertEqual(first[site], -1)
            self.assertEqual(sign[site], 1 if cause == 1 else -1)
            self.assertEqual(read(1)[-1][site], -1)
            db.execute("SAVEPOINT probe")
            db.execute(REPAIR)
            self.assertEqual(read(0)[0][1], -1 if cause == 0 else 1)
            db.execute("ROLLBACK TO probe")
            db.execute("RELEASE probe")
            np.testing.assert_array_equal(read(2)[-1], sign)
        self.assertEqual(tables[0], tables[2])
        self.assertNotEqual(tables[0], tables[1])

    def test_published(self):
        s = m.read(9402)
        self.assertTrue(m.read(9403)["reproduced"])
        self.assertEqual(s["hits"].shape, (2, 3, 128, 6, 3, 4, 3))
        np.testing.assert_array_equal(s["hits"][..., 0], s["hits"][..., 2])
        np.testing.assert_array_equal(
            s["hits"][:, 2, :, :, 1, 0, :], s["hits"][:, 2, :, :, 1, 2, :]
        )
