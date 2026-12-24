"""Synthetic route margins, intervention traces and mocked sealed inputs."""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import rtm_repair_memodaydory_route_score as score
from test_repair_memodaydory_route_check import fixture


def example():
    raw, inputs, _ = fixture()
    raw["position"] = np.full((8, 8), 10, np.int64)
    raw["spans"] = np.tile([[[2, 4], [6, 8]], [[6, 8], [2, 4]]], (8, 4, 1, 1)).astype(
        np.int64
    )
    mass = np.empty((6, 8, 8, 24, 2), np.float32)
    mass[:] = [0.125, 0.25]
    mass[0] *= 2
    mass[2] *= 0.5
    diag = np.empty((6, 8, 8, 5), np.float32)
    diag[..., :2] = mass.mean(3)
    diag[..., 2:] = [2, 1, 0.5]
    diag[:, 0, :, 2:] = [2, 3, 1]
    vectors = np.zeros((2, 8, 8, 3072), np.float32)
    vectors[..., 0] = 1
    vectors[:, 0, :, 0] = 2
    raw.update(mass=mass, diag=diag, vectors=vectors)
    return raw, inputs


class RouteScore(unittest.TestCase):
    def test_gate_agreement(self):
        for change in (
            None,
            {12: [22, 22]},
            {6: [22, 22]},
            {8: [0, 0]},
            {13: [24, 18]},
            {11: [26, 26]},
        ):
            raw, inputs, _ = fixture(change)
            result = score.evaluate(raw, *inputs[:3])
            self.assertTrue(score.check(raw, *inputs, result)["reproduced"])
            self.assertEqual(result["superior"], change is None)
            json.dumps(result, allow_nan=False)

    def test_verified_traces(self):
        raw, _ = example()
        trace = score.diagnostics(raw)
        self.assertEqual(trace["clipped"], [8] * 6)
        self.assertEqual(trace["minCapFraction"], [0.5] * 6)
        self.assertEqual(trace["maxCapFraction"], [1] * 6)
        self.assertEqual(trace["maxComponentError"], 0)
        self.assertEqual(trace["maxMassError"], 0)
        self.assertEqual(trace["meanMass"][1], [0.125, 0.25])
        self.assertEqual(trace["medianWritten"], [1] * 6)
        raw["vectors"][0, 0, 0, 1] = 5e-7
        self.assertLess(score.diagnostics(raw)["maxComponentError"], 1e-6)

    def test_invalid_traces(self):
        raw, _ = example()
        for key, cell, value in (
            ("vectors", (1, 0, 0, 0), -2),
            ("vectors", (slice(None), 0, 0, 0), 1),
            ("mass", (0, 0, 0, 0, 0), 0.8),
            ("mass", (1, 0, 0, 0, 1), float("nan")),
            ("diag", (0, 0, 0, 0), 0),
            ("diag", (0, 0, 0, 4), 1.2),
            ("diag", (0, 1, 0, 4), 0.4),
            ("diag", (2, 1, 0, 3), -1),
            ("scores", (0, 0, 0, 0), float("inf")),
            ("spans", (0, 0, 0, 1), 6),
            ("position", (0, slice(2)), 8),
            ("position", (0, 0), 11),
            ("lengths", (0, 0), 11),
            ("baseline", (0, 0), 10**9),
        ):
            bad = raw[key].copy()
            bad[cell] = value
            with (
                self.subTest(key=key, cell=cell),
                self.assertRaises((ValueError, AssertionError)),
            ):
                score.diagnostics({**raw, key: bad})
        # Swap two head masses to preserve both the mean and total.
        for j in (1, 3, 4, 5):
            mass = raw["mass"].copy()
            mass[j, 0, 0, :2, 0] = [0.25, 0]
            with self.subTest(j=j), self.assertRaises(AssertionError):
                score.diagnostics({**raw, "mass": mass})
        for key in ("vectors", "mass", "diag", "position", "spans"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                score.diagnostics({**raw, key: raw[key][:-1]})

    def test_only_join_after_valid_inputs_and_replay_after_verification(self):
        raw, inputs = example()
        targets = Mock(return_value=inputs[:3])
        meta = {"registration": "synthetic"}
        runner = SimpleNamespace(
            expected=lambda: meta,
            schedule=lambda: inputs[3],
            QUESTIONS="q",
            WEIGHTS="w",
            FROZEN="f",
        )
        modules = {
            "rtm_repair_memodaydory_route_run": runner,
            "rtm_repair_memodaydory_mistake_prepare": SimpleNamespace(
                targets=targets, design=lambda _: (None, np.arange(32).reshape(8, 4))
            ),
            "rtm_repair_memodaydory_route_prepare": SimpleNamespace(TEST=object()),
        }
        hashes = {"questions.npz": "q", "weights.npz": "w", "frozen.npz": "f"}
        docs = {"route.json": {**meta, "torch": "synthetic"}}
        folder = Path("dummy")
        with (
            patch.dict(sys.modules, modules),
            patch.object(score.io, "sha", side_effect=lambda p: hashes[p.name]),
            patch.object(score.io, "load", return_value=raw) as load,
            patch.object(
                Path,
                "read_text",
                autospec=True,
                side_effect=lambda p: json.dumps(docs[p.name], allow_nan=False),
            ),
            patch.object(score, "detail", return_value={"checked": True}) as detail,
        ):
            for filename in hashes:
                with (
                    patch.dict(hashes, {filename: "wrong"}),
                    self.assertRaises(ValueError),
                ):
                    score.report("score", folder, "test")
            targets.assert_not_called()
            docs["scores.json"] = score.report("score", folder, "test")
            load.assert_called_with(folder / "route.json", "test")
            with (
                patch.dict(docs["scores.json"], {"cost": False}),
                self.assertRaises(ValueError),
            ):
                score.report("verify", folder, "test")
            docs["check.json"] = score.report("verify", folder, "test")
            self.assertTrue(docs["check.json"]["reproduced"])
            with (
                patch.dict(docs["check.json"], {"seal": "wrong"}),
                self.assertRaises(ValueError),
            ):
                score.report("detail", folder, "test")
            detail.assert_not_called()
            self.assertTrue(score.report("detail", folder, "test")["checked"])
            detail.assert_called_once()
