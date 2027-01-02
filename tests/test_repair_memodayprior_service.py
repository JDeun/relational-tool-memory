"""Independent synthetic replay of the order archive, corruption and rechecks."""

import sqlite3
import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayprior_service as service


class PriorServiceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        trace = []
        db = sqlite3.connect(":memory:")
        db.set_trace_callback(trace.append)
        with patch.object(service.sqlite3, "connect", return_value=db):
            cls.public, cls.private = service.generate(1729, 1234)
        cls.queries = [s for s in trace if s.strip().startswith("SELECT")]

    def setUp(self):
        self.mask = np.zeros((5, 2, 512, 8), dtype=bool)

    def test_public_history_and_damage(self):
        self.assertEqual(
            set(self.public),
            {"prompt", "dates", "current", "repairs", "prior", "offers", "receipt"},
        )
        self.assertEqual(set(self.private), {"correct", "error"})
        for field in self.public.values():
            self.assertEqual(field.dtype, np.int64)
        self.assertEqual(self.private["correct"].dtype, np.int64)
        self.assertEqual(self.private["error"].dtype, bool)
        old, hidden = service.hazard.generate(1729)
        np.testing.assert_array_equal(self.public["prompt"], old["prompt"])
        np.testing.assert_array_equal(self.public["dates"], old["dates"])
        np.testing.assert_array_equal(self.public["current"], hidden["status"])
        np.testing.assert_array_equal(self.private["error"], hidden["error"])
        hist = old["history"]
        np.testing.assert_array_equal(
            self.public["repairs"], hist[..., 1:] ^ hist[..., :-1]
        )
        wrong = hist[..., -1] != hidden["channel"]
        correct, receipt = self.private["correct"], self.public["receipt"]
        np.testing.assert_array_equal(receipt != correct, wrong)
        np.testing.assert_array_equal(
            (receipt + correct)[wrong], self.public["offers"].sum(axis=-1)[wrong]
        )

    def test_archive_calls_and_order_within_each_prompt(self):
        self.assertEqual(len(self.queries), 8192)
        self.assertTrue(all("FROM policy" in q for q in self.queries))
        # Recreate old inputs, then use row indices in arrival order to check
        # all 32 archive columns and their canonical date-selection rules.
        rng = np.random.default_rng(1234)
        flags = rng.integers(2, size=(256, 32, 2), dtype=np.int64)
        promise = rng.integers(8, size=(256, 32), dtype=np.int64)
        standard = (promise + rng.integers(1, 8, size=(256, 32), dtype=np.int64)) % 8
        offers = np.stack((promise, standard), axis=-1)
        for notice, rule in enumerate(service.episode.permutation() % 4):
            where = self.public["prompt"] == notice
            np.testing.assert_array_equal(where.sum(axis=(1, 2)), [16, 16])
            np.testing.assert_array_equal(self.public["prior"][where], flags[notice])
            np.testing.assert_array_equal(self.public["offers"][where], offers[notice])
            keep = flags[notice, :, rule // 2] == rule % 2
            expected = np.where(keep, promise[notice], standard[notice])
            np.testing.assert_array_equal(self.private["correct"][where], expected)

    def test_sql_checks_scope_and_receipt_independence(self):
        self.mask[0, :, :, :2] = True
        self.mask[1, 1, :4, 1] = True
        self.mask[3, 0, 1, 0] = True
        self.mask[4, 1, -1, -1] = True
        trace = []
        db = sqlite3.connect(":memory:")
        db.set_trace_callback(trace.append)
        with patch.object(service.sqlite3, "connect", return_value=db):
            observed, calls = service.observe(self.mask, self.public, self.private)
        self.assertEqual(observed.dtype, np.int64)
        self.assertEqual(calls.dtype, np.int64)
        np.testing.assert_array_equal(
            calls, [[1024, 1024], [0, 4], [0, 0], [1, 0], [0, 1]]
        )
        correct = self.private["correct"]
        other = self.public["offers"].sum(axis=-1) - correct
        expected = np.where(self.private["error"], other, correct)
        np.testing.assert_array_equal(observed, np.where(self.mask, expected, -1))
        queries = [s for s in trace if s.strip().startswith("SELECT")]
        self.assertEqual(len(queries), 2054)
        for sql, account in zip(
            queries, np.nonzero(self.mask.reshape(5, -1))[1], strict=True
        ):
            self.assertIn(f"WHERE account = {account}\n", sql)
        flipped = self.public["offers"].sum(axis=-1) - self.public["receipt"]
        again, _ = service.observe(
            self.mask, {**self.public, "receipt": flipped}, self.private
        )
        np.testing.assert_array_equal(again, observed)

    def test_no_checks(self):
        observed, calls = service.observe(self.mask, self.public, self.private)
        self.assertTrue((observed == -1).all())
        self.assertTrue((calls == 0).all())

    def test_reject_malformed_inputs_before_query(self):
        excess = self.mask.copy()
        excess[2, 1, 0, :3] = True
        offers = self.public["offers"]
        with patch.object(service.sqlite3, "connect") as connect:
            for bad in (self.mask.astype(int), self.mask[:, :, :-1], excess):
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

    def test_missing_record_fails_closed(self):
        self.mask[0, 0, 0, 0] = True
        setup = service._provision

        def missing(db, accounts, *args):
            setup(db, [], *args)

        with (
            patch.object(service, "_provision", side_effect=missing),
            self.assertRaises(RuntimeError),
        ):
            service.observe(self.mask, self.public, self.private)
