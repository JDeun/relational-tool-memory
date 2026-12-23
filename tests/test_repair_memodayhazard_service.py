"""Synthetic checks of assignment drift, intervention scope and receipt noise."""

import sqlite3
import unittest
from itertools import product
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayhazard_service as service


class HazardServiceTest(unittest.TestCase):
    def setUp(self):
        self.public, self.private = service.generate(1729)
        self.mask = np.zeros((6, 2, 512, 8), dtype=bool)

    def test_public_and_private_layout_and_replay(self):
        self.assertEqual(set(self.public), {"prompt", "history", "changes", "dates"})
        self.assertEqual(set(self.private), {"risk", "status", "channel", "error"})
        for ledger, replay in zip(
            (self.public, self.private), service.generate(1729), strict=True
        ):
            for key, values in ledger.items():
                extra = {
                    "history": (17,),
                    "changes": (2,),
                    "dates": (2,),
                    "status": (2,),
                }
                self.assertEqual(values.shape, (2, 512, 8) + extra.get(key, ()))
                dtype = {"risk": np.float64, "error": bool}.get(key, np.int64)
                self.assertEqual(values.dtype, dtype)
                np.testing.assert_array_equal(values, replay[key])
        for env in self.public["prompt"]:
            np.testing.assert_array_equal(
                np.sort(env.ravel()), np.repeat(np.arange(256), 16)
            )
        self.assertFalse(np.array_equal(*self.public["prompt"]))
        days = self.public["dates"]
        self.assertTrue(((days >= 0) & (days < 8)).all())
        self.assertTrue((days[..., 0] != days[..., 1]).all())
        self.assertEqual(len(np.unique(days.reshape(-1, 2), axis=0)), 56)
        status = self.private["status"]
        channel = self.private["channel"]
        self.assertTrue(np.isin(channel, (0, 1)).all())
        self.assertTrue(np.isin(status, (0, 1)).all())
        for flag in (0, 1):
            decoded = np.take_along_axis(
                self.public["changes"], (channel ^ flag)[..., None], axis=-1
            )
            np.testing.assert_array_equal(decoded[..., 0], status[..., flag])

    def test_risk_reverses_only_for_current_channel(self):
        hist = self.public["history"]
        self.assertTrue(np.isin(hist, (0, 1)).all())
        risk = self.private["risk"]
        self.assertEqual(set(np.unique(risk)), {0.05, 0.45})
        for env in range(2):
            for p in (0.05, 0.45):
                group = risk[env] == p
                self.assertAlmostEqual(group.mean(), 0.50, delta=0.04)
                past = hist[env][group]
                self.assertAlmostEqual(past[:, 0].mean(), 0.50, delta=0.05)
                switches = past[:, 1:] != past[:, :-1]
                self.assertAlmostEqual(switches.mean(), p, delta=0.015)
                now = self.private["channel"][env][group] != past[:, -1]
                self.assertAlmostEqual(
                    now.mean(), p if env == 0 else 0.50 - p, delta=0.05
                )
                self.assertAlmostEqual(
                    self.private["error"][env][group].mean(), 0.20, delta=0.04
                )
                carrier, warehouse = self.private["status"][env][group].T
                freq = np.bincount(carrier * 2 + warehouse) / group.sum()
                np.testing.assert_allclose(freq, np.full(4, 0.25), atol=0.045)

    def test_sql_scope_shared_responses_and_call_counts(self):
        # Cover every combination of channel, state and reporting error.
        for i, (sku, c, w, error) in enumerate(product((0, 1), repeat=4)):
            key = (i % 2, i // 4, (i // 2) % 2)
            self.private["channel"][key] = sku
            self.private["status"][key] = c, w
            self.private["error"][key] = error
            self.mask[(0,) + key] = True
        self.mask[1, 1, :4, 0] = True
        self.mask[5, 0, -1, -1] = True
        trace = []
        db = sqlite3.connect(":memory:")
        db.set_trace_callback(trace.append)
        with patch.object(service.sqlite3, "connect", return_value=db):
            observed, calls = service.observe(self.mask, self.private)
        self.assertEqual(observed.dtype, np.int64)
        self.assertEqual(calls.dtype, np.int64)
        expected = self.private["channel"] ^ self.private["error"]
        np.testing.assert_array_equal(observed, np.where(self.mask, expected, -1))
        np.testing.assert_array_equal(
            calls, [[8, 8], [0, 4], [0, 0], [0, 0], [0, 0], [1, 0]]
        )
        queries = [s for s in trace if s.strip().startswith("SELECT")]
        self.assertEqual(len(queries), 21)
        for sql, account in zip(
            queries, np.nonzero(self.mask.reshape(6, -1))[1], strict=True
        ):
            self.assertIn(f"WHERE account = {account}\n", sql)

    def test_no_selection(self):
        observed, calls = service.observe(self.mask, self.private)
        self.assertTrue((observed == -1).all())
        self.assertTrue((calls == 0).all())

    def test_reject_invalid_inputs_before_sql(self):
        excess = self.mask.copy()
        excess[2, 1, 0, :3] = True
        with patch.object(service.sqlite3, "connect") as connect:
            for mask in (self.mask.astype(int), self.mask[:, :, :-1], excess):
                with self.assertRaises(ValueError):
                    service.observe(mask, self.private)
            for key, bad in (
                ("status", self.private["status"] + 1),
                ("channel", self.private["channel"].astype(float)),
                ("channel", self.private["channel"][0]),
                ("error", self.private["error"].astype(int)),
            ):
                with self.assertRaises(ValueError):
                    service.observe(self.mask, {**self.private, key: bad})
            connect.assert_not_called()

    def test_missing_response_fails_closed(self):
        self.mask[0, 0, 0, 0] = True
        setup = service._provision

        def missing(db, accounts, *args):
            setup(db, [], *args)

        with (
            patch.object(service, "_provision", side_effect=missing),
            self.assertRaises(RuntimeError),
        ):
            service.observe(self.mask, self.private)
