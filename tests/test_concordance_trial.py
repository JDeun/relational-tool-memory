"""Exercise release routing, execution boundaries and legacy calls on synthetic tools."""

import unittest
from types import SimpleNamespace
from unittest.mock import call, patch

import numpy as np
import rtm_concordance_trial as t
import rtm_priority_trial as prior


class SyntheticError(Exception):
    pass


class ConcordanceTrial(unittest.TestCase):
    def setUp(self):
        names = tuple(f"toy{i}" for i in range(12))
        notes = {n: ((n + "a", n + "b"), (n + "c", n + "d")) for n in names}
        self.calls = []

        def compound(name, marker, *, reverse, strict):
            self.assertTrue(strict)
            self.calls.append(("compound", name, marker, int(reverse)))
            message = name + str(int(reverse))
            return 1, "SyntheticError", marker + message, message

        def operations(name, marker):
            def act(i):
                self.calls.append(("single", name, marker, i))
                raise SyntheticError(marker + ":" + name + str(i))

            return lambda: act(0), lambda: act(1)

        native = SimpleNamespace(
            NAMES=names,
            NOTES=notes,
            ERRORS=(SyntheticError,),
            run=compound,
            operations=operations,
            redact=lambda name, raw: raw.split(":")[1],
        )
        self.source = SimpleNamespace(native=native, DEST="synthetic")
        self.digest = "synthetic hash"
        self.messages = np.array(
            [["unused"] * 2] * 16 + [[n + "0", n + "1"] for n in names]
        )
        # Mix operations within tools to catch any hardcoded target pattern.
        self.notes = np.array(
            [[["unused"] * 2] * 2] * 16
            + [((n + "c", n + "a"), (n + "d", n + "b")) for n in names]
        )
        self.load = self.enterContext(
            patch.object(
                prior.base.data.io,
                "load",
                return_value={"notes": self.notes, "messages": self.messages},
            )
        )
        self.enterContext(patch.object(prior.data, "native", None))
        self.mask = np.zeros((2, 12), bool)
        self.mask[0, [3, 8]] = True
        self.mask[1, [3, 9]] = True

    def test_new_release_only_and_temporal_separation(self):
        v = t.observe(self.source, self.digest)
        self.assertEqual(set(v), {"observed", "initialLog"})
        self.assertEqual(v["initialLog"].shape, (96, len(t.INITIAL_COLUMNS)))
        self.assertEqual(len(self.calls), 96)
        self.assertTrue(all(kind == "compound" for kind, *_ in self.calls))
        checks = t.purchase(self.mask, self.source, self.digest)
        self.assertEqual(set(checks), {"probe", "probeLog"})
        self.assertEqual(checks["probeLog"].shape, (32, len(t.PROBE_COLUMNS)))
        self.assertEqual(len(self.calls), 128)
        for direction, order, flip, tool in np.ndindex(2, 2, 2, 12):
            k = direction, order, flip, tool
            self.assertEqual(v["observed"][k], order ^ flip)
            for j, bit in enumerate((flip, order ^ flip)):
                self.assertEqual(
                    checks["probe"][(j, *k)], bit if self.mask[j, tool] else 2
                )
        for row, event in zip(checks["probeLog"], self.calls[96:], strict=True):
            probe, _, order, _, tool = map(int, row[:5])
            self.assertTrue(self.mask[probe, tool])
            self.assertEqual(
                event,
                (
                    "compound" if probe else "single",
                    f"toy{tool}",
                    row[6],
                    order if probe else 0,
                ),
            )
        markers = {marker for _, _, marker, _ in self.calls}
        self.assertEqual(len(markers), 128)
        out = t.targets(self.source, self.digest)
        self.assertEqual(set(out), {"truth", "targets"})
        self.assertEqual(out["targets"].shape, (192, len(t.TARGET_COLUMNS)))
        for d, c, i in np.ndindex(2, 2, 48):
            self.assertEqual(out["truth"][d, c, i], (i % 2) ^ d ^ c)
        self.assertEqual(len(self.calls), 320)
        self.assertTrue(
            all(
                kind == "single" and marker not in markers
                for kind, _, marker, _ in self.calls[128:]
            )
        )
        self.assertEqual(self.load.call_args_list, [call("synthetic", self.digest)] * 3)

    def test_legacy_default_and_explicit_release_are_identical(self):
        with patch.object(prior.data, "native", self.source.native):
            for old, new, args in (
                (prior.observe, t.observe, ()),
                (prior.purchase, t.purchase, (self.mask,)),
                (prior.targets, t.targets, ()),
            ):
                legacy = old(*args)
                self.load.assert_called_with(prior.data.DEST, prior.plan.OBS)
                explicit = new(*args, self.source, self.digest)
                self.load.assert_called_with(self.source.DEST, self.digest)
                self.assertEqual(set(legacy), set(explicit))
                for key, values in legacy.items():
                    np.testing.assert_array_equal(values, explicit[key])

    def test_invalid_or_empty_checks_and_failed_lock(self):
        for mask in (self.mask.T, self.mask.astype(int)):
            with self.assertRaises(ValueError):
                t.purchase(mask, self.source, self.digest)
        out = t.purchase(np.zeros_like(self.mask), self.source, self.digest)
        np.testing.assert_array_equal(out["probe"], 2)
        self.load.assert_not_called()
        self.load.side_effect = ValueError("digest mismatch")
        for fn, args in ((t.observe, ()), (t.purchase, (self.mask,)), (t.targets, ())):
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                fn(*args, self.source, self.digest)
        self.assertFalse(self.calls)

    def test_rejects_cross_tool_mix_before_execution(self):
        self.notes[16, 0, 0], self.notes[17, 0, 0] = (
            self.notes[17, 0, 0],
            self.notes[16, 0, 0],
        )
        with self.assertRaises(ValueError):
            t.observe(self.source, self.digest)
        self.assertFalse(self.calls)
