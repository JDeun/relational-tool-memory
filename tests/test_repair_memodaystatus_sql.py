"""Synthetic intervention budgets, hidden remapping and receipt-only inference."""

import sqlite3
import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaystatus_sql as service


class StatusServiceTest(unittest.TestCase):
    def test_budget_and_visibility(self):
        db = sqlite3.connect(":memory:")
        log = []
        db.set_trace_callback(log.append)
        with patch.object(service.sqlite3, "connect", return_value=db):
            public, private = service.generate(5, 12)
        self.assertEqual(
            set(public), {"base", "oldProbe", "newProbe", "current", "dates", "calls"}
        )
        self.assertEqual(set(private), {"status", "oldChannel", "newChannel"})
        selects = [s for s in log if s.strip().startswith("SELECT")]
        self.assertEqual(len(selects), 84)
        self.assertEqual(public["calls"].shape, ())
        self.assertEqual(public["calls"], 84)
        self.assertTrue(
            all(x.dtype == np.int64 for x in (*public.values(), *private.values()))
        )
        for k in ("base", "oldProbe", "newProbe", "dates", "current"):
            self.assertEqual(public[k].shape, (12, 4, 2) if k == "current" else (12, 2))
            self.assertTrue(np.logical_and(public[k] >= 0, public[k] < 8).all())
        self.assertTrue((public["dates"][:, 0] != public["dates"][:, 1]).all())

    def test_channel_and_emission_contract(self):
        p, h = service.generate(14, 16)
        old, new = h["oldChannel"], h["newChannel"]
        counts = np.sort((2 * old + (old != new)).reshape(-1, 4), axis=1)
        np.testing.assert_array_equal(counts, np.tile(np.arange(4), (4, 1)))
        for i, states in enumerate(h["status"]):
            np.testing.assert_array_equal(np.sort(states @ [2, 1]), np.arange(4))
            replies = p["current"][i]
            unchanged = replies[(states == [0, 0]).all(1)][0]
            changed = replies[(states == [1, 1]).all(1)][0]
            np.testing.assert_array_equal(unchanged, p["base"][i])
            self.assertTrue((changed != unchanged).all())
            for flag, row in zip(states, replies, strict=True):
                np.testing.assert_array_equal(
                    row, np.where(flag[[new[i], 1 - new[i]]], changed, unchanged)
                )
            for name, channel in (("oldProbe", old[i]), ("newProbe", new[i])):
                pred = unchanged.copy()
                pred[channel] = changed[channel]
                np.testing.assert_array_equal(p[name][i], pred)

    def test_reprobe_and_restoration(self):
        p, h = service.generate(17, 20)
        expected = 1 - 2 * h["status"]
        stale = service.infer(p["base"], p["oldProbe"], p["current"])
        fresh = service.infer(p["base"], p["newProbe"], p["current"])
        swap = h["oldChannel"] != h["newChannel"]
        np.testing.assert_array_equal(fresh, expected)
        np.testing.assert_array_equal(stale[~swap], expected[~swap])
        np.testing.assert_array_equal(stale[swap], expected[swap, :, ::-1])
        np.testing.assert_array_equal((stale != expected).any(2).sum(1), 2 * swap)
        corrupt = p["newProbe"].copy()
        corrupt[swap] = p["oldProbe"][swap]
        np.testing.assert_array_equal(
            service.infer(p["base"], corrupt, p["current"]), stale
        )
        corrupt[swap] = p["newProbe"][swap]
        np.testing.assert_array_equal(
            service.infer(p["base"], corrupt, p["current"]), fresh
        )

    def test_reproducible(self):
        for a, b in zip(
            service.generate(13, 8), service.generate(13, np.int32(8)), strict=True
        ):
            for k in a:
                np.testing.assert_array_equal(a[k], b[k])

    def test_invalid_inputs(self):
        for n in (True, 4.0):
            with self.assertRaises(TypeError):
                service.generate(6, n)
        for n in (0, -4, 1, 6):
            with self.assertRaises(ValueError):
                service.generate(6, n)
        base = np.array([[0, 1]])
        probe = np.array([[2, 1]])
        current = np.array([[[2, 3], [0, 1], [0, 3], [2, 1]]])
        for invalid in (
            base,
            base + 1,
            probe.astype(float),
            probe + 8,
            probe - 2,
            probe.ravel(),
        ):
            with self.assertRaises(ValueError):
                service.infer(base, invalid, current)
        for invalid in (current[:, 1:], current.astype(bool), current + 8, current - 1):
            with self.assertRaises(ValueError):
                service.infer(base, probe, invalid)
        np.testing.assert_array_equal(
            service.infer(base, probe, current), [[[-1, -1], [1, 1], [1, -1], [-1, 1]]]
        )
