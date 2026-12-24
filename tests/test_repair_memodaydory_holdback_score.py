"""Synthetic probes, antisymmetric writes and mocked post-seal scoring."""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import rtm_repair_memodaydory_holdback_score as score
from test_repair_memodaydory_isolate_score import example as previous


def example():
    raw, (yes, conflict, english, _) = previous()
    order = np.tile(np.arange(30, dtype=np.int64), (8, 1))
    raw["order"] = order
    for key in ("scores", "ns", "peak", "baseline"):
        raw[key] = np.concatenate([raw[key], raw[key][[8, 9, 11, 14, 20, 20]]])
    s = raw["scores"]
    s[8, 7, 0] *= -1
    s[7, 6, 0] *= -1
    s[27] *= 2
    s[28] = s[27] + (s[20] - s[14])
    gap = s[20].astype(float) - s[20, ..., ::-1]
    s[29] = s[20] + 0.5 * gap * np.abs(gap) / (np.abs(gap) + np.log(3))
    rng = np.random.default_rng(72)
    h = rng.standard_normal((2, 8, 8, 3072)).astype(np.float32)
    h[:, 2, 1::2] = h[:, 2, ::2]
    h[:, 3, ::2] = 0
    h[:, 4, 1::2] = h[:, 4, ::2] + 0.01
    h[:, 6] = 0
    for i in (1, 2, 4, 5, 6, 7):
        state = h[int(i == 2)].astype(float)
        for b, t in np.ndindex(8, 4):
            a = 2 * t
            diff = (state[b, a] - state[b, a + 1]) / 2
            limit = 0.05 * min(np.linalg.norm(z) for z in state[b, a : a + 2])
            length = np.linalg.norm(diff)
            gate = raw["diag"][i, b, a, 1]
            vec = (
                diff * min(1, limit / max(length, 1e-30)) * gate * (-1 if i == 4 else 1)
            )
            used = np.linalg.norm(vec)
            raw["vectors"][i, b, a : a + 2] = [vec, -vec]
            raw["diag"][i, b, a : a + 2, 2:] = [
                limit,
                length,
                used,
                used / limit if limit else 0,
            ]
    raw["h42"] = h[[0, 1, 0, 1, 1]]
    for k in ("vectors", "diag"):
        raw[k] = np.concatenate([raw[k], raw[k][[1, 2, 1, 2, 2]]])
    raw["vectors"][10] *= -1
    return raw, (yes, conflict, english, order)


class HoldbackScore(unittest.TestCase):
    def test_validation_and_gates(self):
        raw, inputs = example()
        trace = score.diagnostics(raw)
        self.assertLess(trace["maxDirectionError"], 1e-6)
        self.assertEqual(trace["amplificationChangesAtZero"], 0)
        self.assertEqual(trace["boundChangesAtZero"], 0)
        saved = score.evaluate(raw, *inputs[:3])
        self.assertTrue(saved["superior"])
        self.assertEqual(saved["bestDirect"], 1)
        self.assertTrue(score.check(raw, *inputs, saved)["reproduced"])
        for i in range(30):
            if i == 24:
                continue
            changed = raw["scores"].copy()
            changed[i] = changed[24]
            updated = {**raw, "scores": changed}
            got = score.evaluate(updated, *inputs[:3])
            self.assertFalse(got["superior"])
            self.assertTrue(score.check(updated, *inputs, got)["reproduced"])
        for k in ("ns", "peak"):
            changed = raw[k].copy()
            changed[24, 0] += 1
            self.assertFalse(score.evaluate({**raw, k: changed}, *inputs[:3])["cost"])

    def test_reject_consistent_but_wrong_direction(self):
        raw, _ = example()
        # Same norms, gates, paths, ratios and signs, yet wrong state basis.
        raw["vectors"] = np.roll(raw["vectors"], 1, axis=-1)
        with self.assertRaises(AssertionError):
            score.diagnostics(raw)

    def test_tampered_arms(self):
        raw, _ = example()
        for k, idx in (
            ("scores", 28),
            ("scores", 29),
            ("diag", 8),
            ("vectors", 11),
            ("h42", 0),
            ("h42", 4),
        ):
            bad = raw[k].copy()
            bad[idx] += 2
            with self.subTest(k=k, idx=idx), self.assertRaises(AssertionError):
                score.diagnostics({**raw, k: bad})
        for k in raw.keys() - {"order"}:
            with self.subTest(k=k), self.assertRaises(ValueError):
                score.diagnostics({**raw, k: raw[k][:-1]})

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
            "rtm_repair_memodaydory_holdback_run": runner,
            "rtm_repair_memodaydory_mistake_prepare": SimpleNamespace(
                targets=targets, design=lambda _: (None, np.arange(32).reshape(8, 4))
            ),
            "rtm_repair_memodaydory_holdback_prepare": SimpleNamespace(TEST=object()),
        }
        hashes = {"questions.npz": "q", "weights.npz": "w", "frozen.npz": "f"}
        docs = {"holdback.json": {**meta, "torch": "synthetic"}}
        folder = Path("dummy")
        read_text = Path.read_text

        def read(path, *args, **kwargs):
            if path.parent == folder:
                return json.dumps(docs[path.name], allow_nan=False)
            return read_text(path, *args, **kwargs)

        with (
            patch.dict(sys.modules, modules),
            patch.object(score.io, "sha", side_effect=lambda p: hashes[p.name]),
            patch.object(score.io, "load", return_value=raw) as load,
            patch.object(
                Path,
                "read_text",
                autospec=True,
                side_effect=read,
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
            load.assert_called_with(folder / "holdback.json", "test")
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
