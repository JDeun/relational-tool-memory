"""Synthetic exceptions only. No fixture archive, real library calls or model reads."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_priority_trial as t


class PriorityTrial(unittest.TestCase):
    def setUp(self):
        self.cases = [
            (f"toy{i}", op, (f"first{i}", f"second{i}"))
            for i in range(12)
            for op in (0, 0, 1, 1)
        ]
        self.calls = []

        def run(name, marker, *, reverse, strict):
            self.assertTrue(strict)
            self.assertIsInstance(reverse, bool)
            self.calls.append(("compound", name, marker, int(reverse)))
            clean = ("first", "second")[reverse] + name[3:]
            return 1, "ValueError", "raw " + clean, clean

        def operations(name, marker):
            def act(i):
                self.calls.append(("single", name, marker, i))
                raise ValueError("raw " + ("first", "second")[i] + name[3:])

            return lambda: act(0), lambda: act(1)

        fake = SimpleNamespace(
            run=run,
            operations=operations,
            ERRORS=(ValueError,),
            redact=lambda name, s: s.removeprefix("raw "),
        )
        self.native = fake
        self.enterContext(patch.object(t.data, "native", fake))
        self.loader = self.enterContext(
            patch.object(t.base, "cases", return_value=self.cases)
        )

    def test_initial_and_purchased_bits_and_isolation(self):
        initial = t.observe()
        self.loader.assert_called_once_with(self.native, t.data.DEST, t.plan.OBS)
        observed = initial["observed"]
        self.assertEqual(observed.shape, (2, 2, 2, 12))
        self.assertEqual(observed.dtype, np.uint8)
        self.assertEqual(initial["initialLog"].shape, (96, len(t.INITIAL_COLUMNS)))
        self.assertEqual(len(self.calls), 96)
        self.assertTrue(all(call[0] == "compound" for call in self.calls))
        mask = np.zeros((2, 12), dtype=bool)
        mask[0, [1, 4, 7, 9]] = True
        mask[1, [4, 11]] = True
        out = t.purchase(mask)
        probe = out["probe"]
        self.assertEqual(probe.shape, (2, 2, 2, 2, 12))
        self.assertEqual(probe.dtype, np.uint8)
        self.assertEqual(out["probeLog"].shape, (48, len(t.PROBE_COLUMNS)))
        self.assertEqual(len(self.calls), 96 + 48)
        for d, s, c, i in np.ndindex(observed.shape):
            self.assertEqual(observed[d, s, c, i], s ^ c)
            self.assertEqual(probe[0, d, s, c, i], c if mask[0, i] else 2)
            self.assertEqual(probe[1, d, s, c, i], s ^ c if mask[1, i] else 2)
        for row, call in zip(out["probeLog"], self.calls[96:], strict=True):
            kind, d, s, c, i = map(int, row[:5])
            self.assertEqual(
                call,
                ("compound" if kind else "single", f"toy{i}", row[6], s if kind else 0),
            )
            self.assertEqual(int(row[-2]), 1 ^ d ^ c ^ (s if kind else 0))
            self.assertEqual(int(row[-1]), probe[kind, d, s, c, i])
        markers = {call[2] for call in self.calls}
        self.assertEqual(len(markers), len(self.calls))
        self.assertTrue(
            all(m.isascii() and m.islower() and m.isalpha() for m in markers)
        )
        targets = t.targets()
        self.assertEqual(targets["targets"].shape, (192, len(t.TARGET_COLUMNS)))
        self.assertEqual(targets["truth"].shape, (2, 2, 48))
        for d, c, i in np.ndindex(2, 2, 48):
            self.assertEqual(targets["truth"][d, c, i], 1 ^ d ^ c ^ self.cases[i][1])
        self.assertEqual(len(self.calls), 144 + 192)
        self.assertTrue(
            all(
                op == "single" and marker not in markers
                for op, _, marker, _ in self.calls[144:]
            )
        )

    def test_invalid_or_empty_union_never_executes(self):
        for mask in (np.ones((2, 12)), np.zeros(12, bool), np.zeros((12, 2), bool)):
            with self.assertRaises(ValueError):
                t.purchase(mask)
        result = t.purchase(np.zeros((2, 12), bool))
        self.assertEqual(result["probeLog"].shape, (0, len(t.PROBE_COLUMNS)))
        np.testing.assert_array_equal(result["probe"], 2)
        self.assertFalse(self.calls)

    def test_invalid_historical_or_observed_strings(self):
        for clean in ("", " ", "unknown", "second0"):
            self.native.run = lambda *a, s=clean, **kw: (1, "Error", "raw", s)
            with self.assertRaises(ValueError):
                t.observe()
        self.native.operations = lambda *args: (lambda: None, lambda: None)
        with self.assertRaises(ValueError):
            t.purchase(np.ones((2, 12), bool))
        self.cases[3] = self.cases[4]
        with self.assertRaises(ValueError):
            t.targets()
