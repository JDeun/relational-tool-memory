"""Twin cause generation, sign shifts and conflict-only probe selection."""

import unittest

import numpy as np
import rtm_repair_memodaysignshift_sql as sql

eq = np.testing.assert_array_equal


class SignShiftTest(unittest.TestCase):
    def test_graph_and_one_change_per_sector(self):
        sector, sign = sql.graph(610)
        eq(np.bincount(sector), [4, 4])
        self.assertTrue(np.isin(sign, (-1, 1)).all())
        before = sign.copy()
        changed = sql.reverse(sector, sign, 245)
        eq(sign, before)
        eq(np.sort(sector[changed != sign]), [0, 1])
        eq(changed[changed != sign], -sign[changed != sign])
        eq(sql.graph(610), (sector, sign))
        eq(sql.reverse(sector, sign, 245), changed)

    def test_orientation_and_sql(self):
        sector, sign = sql.graph(372)
        state = sql.hidden(67, 824, 0.65, 0.12, sector, sign)
        rng = np.random.default_rng(824)
        history = rng.integers(2, size=(67, 8, 8), dtype=np.int64)
        latent = rng.integers(2, size=(67, 2)) * 2 - 1
        u = rng.random((67, 8)) < 0.65
        v = rng.random((67, 8)) < 0.12
        noise = rng.random((67, 8)) < 0.10
        for g in range(8):
            take_u = latent[:, sector[g]] == sign[g]
            for mask, b, s in ((take_u, u, v), (~take_u, v, u)):
                eq(state["b"][0, mask, g], b[mask, g])
                eq(state["s"][0, mask, g], s[mask, g])
        eq(state["b"], state["s"][::-1])
        eq(state["noise"], noise)
        with sql.Service(state) as db:
            old, report = db.observe()
            eq(old, history, strict=True)
            eq(report, history ^ (u ^ v)[..., None], strict=True)
            truth = db.truth()
            eq(truth, history ^ state["s"][..., None], strict=True)
            for twin in range(2):
                eq(report, truth[twin] ^ state["b"][twin, ..., None])
            ids = sql.probes(old, report, 713)
            got = db.check(ids)
            eq(
                got,
                np.take_along_axis(state["b"] ^ noise, ids[None], axis=2),
                strict=True,
            )

    def test_reversal_keeps_reports_and_plan_fixed(self):
        sector, sign = sql.graph(9)
        shift = sql.reverse(sector, sign, 6)

        def read(current):
            h = sql.hidden(21, 46, 1, 0, sector, current)
            with sql.Service(h) as db:
                old, report = db.observe()
                return old, report, sql.probes(old, report, 71), db.truth()

        first, second = read(sign), read(shift)
        for a, b in zip(first[:3], second[:3], strict=True):
            eq(a, b, strict=True)
        eq(
            first[3] ^ second[3],
            np.broadcast_to((sign != shift)[:, None], first[3].shape),
        )

    def test_conflicts_first_with_random_ties(self):
        old = np.zeros((256, 8, 8), dtype=np.int64)
        d = (np.arange(256)[:, None] >> np.arange(8)) & 1
        report = old ^ d[..., None]
        ids = sql.probes(old, report, 457)
        self.assertEqual(ids.shape, (256, 2))
        self.assertTrue(np.all(ids[:, 0] < ids[:, 1]))
        selected = np.take_along_axis(d, ids, axis=1)
        eq(selected.sum(1), np.minimum(2, d.sum(1)))
        eq(ids, sql.probes(1 - old, 1 - report, 457))
        self.assertTrue((ids != sql.probes(old, report, 458)).any())
        self.assertEqual(len(np.unique(sql.probes(old, old, 457), axis=0)), 28)

    def test_invalid_graph_and_data(self):
        sector, sign = sql.graph(15)
        with self.assertRaises(ValueError):
            sql.hidden(2, 2, 0.5, 0.1, np.zeros(8, dtype=int), sign)
        with self.assertRaises(ValueError):
            sql.reverse(sector, np.zeros(8, dtype=int), 15)
        with self.assertRaises(ValueError):
            sql.hidden(0, 2, 0.5, 0.1, sector, sign)
        old = np.zeros((1, 8, 8), dtype=np.int64)
        bad = old.copy()
        bad[0, 1, 1] = 1
        with self.assertRaises(ValueError):
            sql.probes(old, bad, 12)
