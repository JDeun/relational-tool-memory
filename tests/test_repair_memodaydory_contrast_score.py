"""Synthetic probes, antisymmetric writes and mocked post-seal scoring."""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import rtm_repair_memodaydory_contrast_score as score


def example():
    conflict = np.tile([True, True, False, False], (8, 1))
    english = np.tile([True, False, True, False], (8, 1))
    yes = np.stack([np.ones_like(conflict), ~conflict], -1)
    order = np.tile(np.arange(16, dtype=np.int64), (8, 1))
    # Candidate improves by precisely two over path 7. The direct paths
    # tie at 48 hits. Both resource guards lie exactly on the 5% boundary.
    scores = np.tile(np.where(yes, 1, -1), (16, 1, 1, 1)).astype(np.float32)
    scores[:, 6:] *= -1
    scores[7:9, 6:] *= -1
    scores[7, 7, 0] *= -1
    scores[1] *= 2
    scores[2] *= 3
    for j, ref in ((13, 0), (14, 2), (15, 1)):
        for batch, pair in np.ndindex(8, 4):
            x, y = map(float, scores[ref, batch, pair])
            delta = (x - y) * abs(x - y) / (2 * (abs(x - y) + np.log(3.0)))
            scores[j, batch, pair] = [x + delta, y - delta]
    ns = np.full((16, 8), 100, np.int64)
    ns[8] = 140
    peak = np.full((16, 8), 100, np.int64)
    peak[8] = 105

    # Probe gaps yield gates 1/2, 3/4 and 0. Include a forced ungated
    # contrast, a binding budget, a zero cap, and an empty displacement.
    diag = np.empty((5, 8, 8, 6), np.float32)
    for j in range(5):
        cap = 2 if j == 1 else 1
        gap = 3 if j == 1 else 1
        for batch in range(8):
            length = (3, 0, 0.5, 1, 1, 1, 1, 1)[batch]
            limit = 0 if batch == 3 else cap
            factor = 0 if batch == 2 else gap
            gate = 1 if j == 2 else factor / (factor + 1)
            written = gate * min(limit, length)
            diag[j, batch, :, 0] = np.tile([-factor * np.log(3), 0], 4)
            diag[j, batch, :, 1:] = [
                gate,
                limit,
                length,
                written,
                written / limit if limit else 0,
            ]
    vec = np.zeros((4, 8, 8, 3072), np.float32)
    for i, j in enumerate((0, 2, 3, 4)):
        vec[i, :, :, 0] = diag[j, :, :, 4] * np.tile([1, -1], 4) * (-1 if j == 3 else 1)
    raw = {
        "scores": scores,
        "order": order.copy(),
        "ns": ns,
        "peak": peak,
        "baseline": np.full((16, 8), 90, np.int64),
        "lengths": np.full((8, 8), 16, np.int64),
        "position": np.full((8, 8), 10, np.int64),
        "spans": np.tile([[[2, 4], [6, 8]], [[6, 8], [2, 4]]], (8, 4, 1, 1)).astype(
            np.int64
        ),
        "vectors": vec,
        "diag": diag,
    }
    return raw, (yes, conflict, english, order)


class ContrastScore(unittest.TestCase):
    def test_agreement_and_gates(self):
        raw, inputs = example()
        saved = score.evaluate(raw, *inputs[:3])
        self.assertTrue(score.check(raw, *inputs, saved)["reproduced"])
        self.assertTrue(saved["superior"])
        self.assertEqual(saved["bestDirect"], 1)
        self.assertEqual(saved["hits"][7:9], [62, 64])
        for arm, gate in (
            (0, "moreCorrect"),
            (4, "betterThanPrior"),
            (6, "betterThanPrior"),
            (7, "improved"),
            (10, "source"),
            (11, "source"),
            *((j, "moreCorrect") for j in (1, 2, 3, 5, 12, 13, 14, 15)),
        ):
            s = raw["scores"].copy()
            s[arm] = s[8]
            altered = {**raw, "scores": s}
            result = score.evaluate(altered, *inputs[:3])
            self.assertTrue(score.check(altered, *inputs, result)["reproduced"])
            self.assertFalse(result[gate])
            self.assertFalse(result["superior"])
        for key in ("ns", "peak"):
            data = raw[key].copy()
            data[8, 0] += 1
            result = score.evaluate({**raw, key: data}, *inputs[:3])
            self.assertFalse(result["cost"])

    def test_trace(self):
        raw, _ = example()
        trace = score.diagnostics(raw)
        json.dumps(trace, allow_nan=False)
        self.assertEqual(trace["paths"], [8, 9, 10, 11, 12])
        self.assertEqual(trace["clipped"], [16] * 5)
        self.assertEqual(trace["medianGate"], [0.5, 0.75, 1.0, 0.5, 0.5])
        self.assertEqual(trace["nonzero"], [40, 40, 48, 40, 40])
        for key in (
            "maxScaleError",
            "maxReverseError",
            "maxComponentError",
            "maxAntisymmetryError",
        ):
            self.assertEqual(trace[key], 0)
        self.assertLess(trace["maxDirectError"], 1e-6)
        raw["vectors"][0, 0, 0, 1] = 5e-7
        self.assertLess(score.diagnostics(raw)["maxComponentError"], 1e-6)

    def test_trace_tampering(self):
        raw, _ = example()
        for key, index, value in (
            ("vectors", (0, 0, 0, 0), -0.5),
            ("vectors", (1, 0, 0, 0), 0.8),
            ("vectors", (2, 0, 0, 0), 0.5),
            ("vectors", (3, 0, 0, 0), -0.5),
            ("diag", (0, 0, 0, 0), 1),
            ("diag", (1, 0, 0, 1), 1.1),
            ("diag", (1, 0, 0, 2), 4),
            ("diag", (2, 0, 0, 1), 0.5),
            ("diag", (3, 0, 0, 3), 2),
            ("diag", (3, 1, 0, 4), -0.2),
            ("diag", (4, 2, 0, 5), 0.8),
            ("scores", (8, 0, 0, 0), float("nan")),
            ("spans", (0, 0, 0, 1), 7),
            ("position", (0, 0), 11),
            ("lengths", (0, 0), 11),
            ("baseline", (0, 0), 200),
        ):
            new = raw[key].copy()
            new[index] = value
            with (
                self.subTest(key=key, index=index),
                self.assertRaises((ValueError, AssertionError)),
            ):
                score.diagnostics({**raw, key: new})
        # Preserve every norm and cross-path identity but break antisymmetry.
        new = raw["vectors"].copy()
        new[:, 0, 0] *= -1
        with self.assertRaises(AssertionError):
            score.diagnostics({**raw, "vectors": new})
        for key in raw.keys() - {"order"}:
            with self.subTest(key=key), self.assertRaises(ValueError):
                score.diagnostics({**raw, key: raw[key][:-1]})

    def test_direct_mapping_and_gate_replay(self):
        raw, _ = example()
        for arm in (0, 1, 2, 13, 14, 15):
            scores = raw["scores"].copy()
            scores[arm, 0, 0, 0] += 1
            with self.subTest(arm=arm), self.assertRaises(AssertionError):
                score.diagnostics({**raw, "scores": scores})
        # Change all probes together, retaining the same saved gates.
        raw["diag"][:, :, ::2, 0] *= 2
        with self.assertRaises(AssertionError):
            score.diagnostics(raw)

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
            "rtm_repair_memodaydory_contrast_run": runner,
            "rtm_repair_memodaydory_mistake_prepare": SimpleNamespace(
                targets=targets, design=lambda _: (None, np.arange(32).reshape(8, 4))
            ),
            "rtm_repair_memodaydory_contrast_prepare": SimpleNamespace(TEST=object()),
        }
        hashes = {"questions.npz": "q", "weights.npz": "w", "frozen.npz": "f"}
        docs = {"contrast.json": {**meta, "torch": "synthetic"}}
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
            load.assert_called_with(folder / "contrast.json", "test")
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
