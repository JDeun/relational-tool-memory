"""Synthetic checks for paired streams, fresh SQL history and limited rechecks."""

import sqlite3
import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaylag_service as service


class LagServiceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panels = []
        cls.selects = 0
        generate = service.archive.generate
        connect = sqlite3.connect

        def record(seed, perm):
            panel = generate(seed, perm)
            cls.panels.append((seed, panel))
            return panel

        def trace(sql):
            if sql.strip().startswith("SELECT"):
                cls.selects += 1

        def traced_db(path):
            db = connect(path)
            db.set_trace_callback(trace)
            return db

        with (
            patch.object(service.archive, "generate", side_effect=record),
            patch.object(sqlite3, "connect", side_effect=traced_db),
        ):
            cls.public, cls.private = service.generate(1729)

    def setUp(self):
        self.mask = np.zeros((3, 2, 128, 64, 8), dtype=bool)

    def test_layout_and_pairing(self):
        self.assertEqual(
            set(self.public),
            {"prompt", "current", "prior", "dates", "offers", "receipt", "count"},
        )
        self.assertEqual(
            set(self.private),
            {"correct", "error", "damaged", "high", "start", "end", "audit"},
        )
        for key, value in {**self.public, **self.private}.items():
            shape = (2, 128, 64, 8)
            if key in {"current", "prior", "dates", "offers"}:
                shape += (2,)
            if key in {"start", "end", "audit"}:
                shape = (128, 64) if key == "audit" else (128,)
            elif key not in {"receipt", "damaged"}:
                np.testing.assert_array_equal(*value)
            self.assertEqual(value.shape, shape)
            self.assertEqual(
                value.dtype, bool if key in {"error", "damaged", "high"} else np.int64
            )
        for key in ("prior", "current"):
            self.assertTrue(np.isin(self.public[key], [0, 1]).all())
        for key in ("dates", "offers"):
            a, b = self.public[key].reshape(-1, 2).T
            self.assertTrue(((a != b) & (a >= 0) & (a < 8) & (b >= 0) & (b < 8)).all())
        self.assertEqual(set(self.private["start"]), set(range(8, 16)))
        self.assertEqual(set(self.private["end"]), set(range(40, 48)))
        freq = np.bincount(self.private["audit"].ravel()) / (128 * 64)
        np.testing.assert_allclose(freq, np.full(8, 0.125), atol=0.02)

    def test_every_sql_record_used_once_per_regime(self):
        self.assertEqual(self.selects, 65536)
        self.assertEqual(len(self.panels), 8)
        self.assertEqual(len({seed for seed, _ in self.panels}), 8)
        prompt = self.public["prompt"][0]
        for i, row in enumerate(prompt):
            np.testing.assert_array_equal(
                np.sort(row.ravel()), np.repeat(np.arange(256), 2)
            )
            panel = self.panels[i // 16][1]
            columns = slice(2 * (i % 16), 2 * (i % 16) + 2)
            order = row.ravel().argsort(kind="stable")
            for field, source in [
                (self.public["prior"], "histFlags"),
                (self.public["offers"], "histDates"),
                (self.private["correct"], "histDay"),
            ]:
                stream = field[0, i].reshape(512, -1)
                expected = panel[source][:, columns].reshape(512, -1)
                np.testing.assert_array_equal(stream[order], expected)
        feature, required = np.divmod(service.episode.permutation()[prompt] % 4, 2)
        actual = np.take_along_axis(
            self.public["prior"][0], feature[..., None], axis=-1
        )[..., 0]
        promise, standard = np.moveaxis(self.public["offers"][0], -1, 0)
        np.testing.assert_array_equal(
            self.private["correct"][0], np.where(actual == required, promise, standard)
        )

    def test_common_draw_and_temporary_reversal(self):
        time = np.arange(64)[None, :, None]
        inside = (time >= self.private["start"][:, None, None]) & (
            time < self.private["end"][:, None, None]
        )
        inside = np.broadcast_to(inside, (128, 64, 8))
        high = self.private["high"][0]
        stable, changed = self.private["damaged"]
        np.testing.assert_array_equal(stable[~inside], changed[~inside])
        self.assertFalse((high & changed & ~stable).any())
        self.assertFalse((~high & stable & ~changed).any())
        self.assertAlmostEqual(high.mean(), 0.5, delta=0.015)
        count = self.public["count"][0]
        self.assertTrue(((count >= 0) & (count <= 16)).all())
        for group, p in ((high, 0.45), (~high, 0.05)):
            self.assertAlmostEqual(count[group].mean() / 16, p, delta=0.005)
            self.assertAlmostEqual(count[group].var(), 16 * p * (1 - p), delta=0.15)
            self.assertAlmostEqual(stable[group].mean(), p, delta=0.02)
            self.assertAlmostEqual(changed[group & inside].mean(), 0.5 - p, delta=0.02)
            self.assertAlmostEqual(
                self.private["error"][0][group].mean(), 0.2, delta=0.02
            )
        correct = self.private["correct"]
        other = self.public["offers"].sum(axis=-1) - correct
        np.testing.assert_array_equal(
            self.public["receipt"], np.where(self.private["damaged"], other, correct)
        )

    def test_shared_sql_responses_and_scope(self):
        self.mask[0, :, :, 3, :2] = True
        self.mask[1, 1, :4, 3, 0] = True
        self.mask[1, 0, -1, -1, -1] = True
        trace = []
        db = sqlite3.connect(":memory:")
        db.set_trace_callback(trace.append)
        with patch.object(service.sqlite3, "connect", return_value=db):
            observed, calls = service.observe(self.mask, self.public, self.private)
        self.assertEqual(observed.dtype, np.int64)
        self.assertEqual(calls.dtype, np.int64)
        np.testing.assert_array_equal(calls, [[256, 256], [1, 4], [0, 0]])
        correct = self.private["correct"]
        other = self.public["offers"].sum(axis=-1) - correct
        expected = np.where(self.private["error"], other, correct)
        np.testing.assert_array_equal(observed, np.where(self.mask, expected, -1))
        queries = [s for s in trace if s.strip().startswith("SELECT")]
        self.assertEqual(len(queries), 517)
        self.assertIn("PRAGMA query_only = ON", trace)
        for sql, account in zip(
            queries, np.nonzero(self.mask.reshape(3, -1))[1], strict=True
        ):
            self.assertIn(f"WHERE account = {account}\n", sql)
        again, subtotal = service.observe(self.mask[:1], self.public, self.private)
        np.testing.assert_array_equal(again, observed[:1])
        np.testing.assert_array_equal(subtotal, calls[:1])

    def test_invalid_inputs_before_sql(self):
        excess = self.mask.copy()
        excess[-1, 1, -1, -1, :3] = True
        offers = self.public["offers"]
        with patch.object(service.sqlite3, "connect") as connect:
            for bad in (
                self.mask.astype(int),
                self.mask[:0],
                self.mask[0],
                self.mask[..., :-1],
                excess,
            ):
                with self.assertRaises(ValueError):
                    service.observe(bad, self.public, self.private)
            for bad in (
                offers[0],
                offers + 8,
                offers[..., [0, 0]],
                offers.astype(float),
            ):
                with self.assertRaises(ValueError):
                    service.observe(
                        self.mask, {**self.public, "offers": bad}, self.private
                    )
            for key, bad in (
                ("correct", self.private["correct"] + 8),
                ("correct", self.private["correct"].astype(float)),
                ("error", self.private["error"][0]),
                ("error", self.private["error"].astype(int)),
            ):
                with self.assertRaises(ValueError):
                    service.observe(self.mask, self.public, {**self.private, key: bad})
            connect.assert_not_called()
