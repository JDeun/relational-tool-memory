"""Paired synthetic captures for the raw and unit-normalized scorecards."""

import json
import sys
import unittest
from pathlib import PurePosixPath
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import rtm_repair_memodaydory_unit_score as score
from test_repair_memodaydory_holdback_score import example as previous


def example():
    prior, (yes, conflict, english, _) = previous()
    layout = np.arange(32).reshape(8, 4)
    numeric = layout // 4 % 2 == layout // 2 % 2
    order = np.tile(np.arange(22, dtype=np.int64), (8, 1))
    paths = [0, 14, 15, 8, 12, 24, 25, 27, 28, 20, 29]
    raw = {
        "order": order.copy(),
        "numeric": numeric,
        "position": prior["position"],
        "spans": prior["spans"],
        "h42": prior["h42"][[0, 1, 3, 4] * 2],
    }
    for key in ("scores", "ns", "peak", "baseline"):
        raw[key] = prior[key][paths * 2]
    for key in ("diag", "vectors"):
        raw[key] = prior[key][[1, 5, 8, 9, 11, 12] * 2]
    for key in ("lengths", "isolatedLengths"):
        raw[key] = np.stack([prior[key], prior[key] + numeric.repeat(2, axis=1)])
    # Conversion repairs one numeric pair. All unmodified prompts stay identical.
    raw["scores"][5, 6, 0] *= -1
    return raw, (yes, conflict, english, order)


class UnitScore(unittest.TestCase):
    def test_every_required_comparison_and_cost_boundary(self):
        raw, inputs = example()
        scores = raw["scores"]
        primary = score.evaluate(raw, *inputs[:3])
        self.assertEqual(primary["hits"][5], 62)
        self.assertEqual(primary["hits"][16], 64)
        self.assertTrue(primary["superior"])
        self.assertEqual(primary["bestDirect"], 1)
        self.assertTrue(score.check(raw, *inputs, primary)["reproduced"])
        for gate, arms in (
            ("moreCorrect", (0, 1, 7, 8, 9, 10, 11, 12, 18, 19, 20, 21)),
            ("betterThanPrior", (2, 3, 4, 6)),
            ("source", (13, 14, 15, 17)),
            ("improved", (5,)),
        ):
            for j in arms:
                changed = scores.copy()
                changed[j] = scores[16]
                data = {**raw, "scores": changed}
                with self.subTest(arm=j):
                    result = score.evaluate(data, *inputs[:3])
                    self.assertFalse(result[gate])
                    self.assertFalse(result["superior"])
                    self.assertTrue(score.check(data, *inputs, result)["reproduced"])
        for key in ("peak", "ns"):
            changed = raw[key].copy()
            changed[16, 0] += 1
            data = {**raw, key: changed}
            card = score.evaluate(data, *inputs[:3])
            self.assertFalse(card["cost"])
            self.assertFalse(card["superior"])
            self.assertTrue(score.check(data, *inputs, card)["reproduced"])
        with self.assertRaises(ValueError):
            score.check(raw, *inputs, {**primary, "superior": False})

    def test_gain_requires_two_hits_and_no_regression_in_either_type(self):
        raw, inputs = example()
        for slot in (0, 2):
            data = {**raw, "scores": raw["scores"].copy()}
            s = data["scores"]
            s[5] = s[16]
            s[5, :2, slot] *= -1
            s[16, 0, 2 - slot] *= -1
            card = score.evaluate(data, *inputs[:3])
            self.assertEqual(card["hits"][16] - card["hits"][5], 2)
            self.assertFalse(card["improved"])
            self.assertTrue(score.check(data, *inputs, card)["reproduced"])
        raw["scores"][5, 6, 0, 0] *= -1
        self.assertFalse(score.evaluate(raw, *inputs[:3])["improved"])

    def test_recorded_state_and_direct_scores_are_checked_in_both_halves(self):
        raw, _ = example()
        trace = score.diagnostics(raw)
        json.dumps(trace, allow_nan=False)
        self.assertLess(trace["maxDirectionError"], 1e-6)
        self.assertLess(trace["maxAmplificationError"], 1e-6)
        self.assertEqual(trace["maxBoundError"], 0)
        self.assertEqual(trace["boundChangesAtZero"], 0)
        self.assertEqual(trace["amplificationChangesAtZero"], 0)
        self.assertEqual(trace["fullTokens"], [1024, 1056])
        self.assertEqual(trace["singleTokens"], [768, 800])
        self.assertEqual(trace["unchangedPromptMaxShift"], 0)
        self.assertEqual(trace["changedByType"][5], [2, 0])
        # This rotates every vector in the same way, preserving all norms
        # and paired sign checks. Only the recorded hidden basis exposes it.
        with self.assertRaises(AssertionError):
            score.diagnostics({**raw, "vectors": np.roll(raw["vectors"], 1, axis=-1)})
        for key, j in (
            ("scores", 8),
            ("scores", 10),
            ("scores", 19),
            ("scores", 21),
            ("h42", 0),
            ("h42", 5),
            ("vectors", 2),
            ("vectors", 9),
            ("diag", 1),
            ("diag", 11),
        ):
            # Perturb a numeric row, leaving the unchanged-prompt checks intact.
            bad = raw[key].copy()
            bad[j, 0, 0, 0] += 2
            with (
                self.subTest(key=key, j=j),
                self.assertRaises((AssertionError, ValueError)),
            ):
                score.diagnostics({**raw, key: bad})

    def test_unchanged_prompts_and_integrity(self):
        raw, inputs = example()
        # A sign change on an unchanged prompt is measured separately.
        moved = raw["scores"].copy()
        moved[16, 0, 2, 0] *= -1
        shifted = {**raw, "scores": moved}
        trace = score.diagnostics(shifted)
        self.assertEqual(trace["unchangedPromptMaxShift"], 2)
        self.assertEqual(trace["changedByType"][5], [2, 1])
        split = score.partitions(shifted, inputs[0])
        self.assertEqual(split["fixed"][5], [2, 0])
        self.assertEqual(split["lost"][5], [0, 1])
        self.assertEqual(split["hits"][16], [32, 31])
        for key, idx in (
            ("lengths", (1, 0, 4)),
            ("isolatedLengths", (1, 0, 4)),
            ("numeric", (0, 2)),
        ):
            bad = raw[key].copy()
            bad[idx] = True if key == "numeric" else bad[idx] + 1
            with self.subTest(key=key), self.assertRaises((ValueError, AssertionError)):
                score.diagnostics({**raw, key: bad})
        for key in raw.keys() - {"order"}:
            with self.subTest(key=key), self.assertRaises(ValueError):
                score.diagnostics({**raw, key: raw[key][:-1]})
        for key in ("scores", "diag", "vectors", "h42"):
            bad = raw[key].copy()
            bad.flat[0] = np.nan
            with self.subTest(key=key), self.assertRaises(ValueError):
                score.diagnostics({**raw, key: bad})

    def test_join_and_verify_order_with_synthetic_manifests(self):
        raw, inputs = example()
        layout = np.arange(32).reshape(8, 4)
        design = Mock(return_value=(None, layout))
        targets = Mock(return_value=inputs[:3])
        meta = {"registration": "test"}
        runner = SimpleNamespace(
            expected=lambda: meta,
            schedule=lambda: inputs[3],
            QUESTIONS="q",
            WEIGHTS="w",
            FROZEN="f",
        )
        modules = {
            "rtm_repair_memodaydory_unit_run": runner,
            "rtm_repair_memodaydory_unit_prepare": SimpleNamespace(TEST=object()),
            "rtm_repair_memodaydory_mistake_prepare": SimpleNamespace(
                targets=targets, design=design
            ),
        }
        docs = {"unit.json": {**meta, "torch": "test"}}
        hashes = {"questions.npz": "q", "weights.npz": "w", "frozen.npz": "f"}

        class Manifest(PurePosixPath):
            def read_text(self):
                return json.dumps(docs[self.name], allow_nan=False)

        folder = Manifest("dummy")
        with (
            patch.dict(sys.modules, modules),
            patch.object(score.io, "sha", side_effect=lambda p: hashes[p.name]),
            patch.object(score.io, "load", return_value=raw) as load,
            patch.object(score, "detail", return_value={"checked": True}) as detail,
        ):
            for filename in hashes:
                with (
                    patch.dict(hashes, {filename: "wrong"}),
                    self.assertRaises(ValueError),
                ):
                    score.report("score", folder, "test")
            with (
                patch.dict(raw, {"order": raw["order"][:, ::-1]}),
                self.assertRaises(ValueError),
            ):
                score.report("score", folder, "test")
            targets.assert_not_called()
            design.return_value = (None, layout[:, [2, 3, 0, 1]])
            with self.assertRaises((AssertionError, ValueError)):
                score.report("score", folder, "test")
            targets.assert_not_called()
            design.return_value = (None, layout)
            docs["scores.json"] = score.report("score", folder, "test")
            load.assert_called_with(folder / "unit.json", "test")
            with (
                patch.dict(docs["scores.json"], {"cost": False}),
                self.assertRaises(ValueError),
            ):
                score.report("verify", folder, "test")
            docs["check.json"] = score.report("verify", folder, "test")
            self.assertTrue(docs["check.json"]["reproduced"])
            self.assertEqual(docs["check.json"]["quantities"]["fixed"][5], [2, 0])
            with (
                patch.dict(docs["check.json"], {"seal": "wrong"}),
                self.assertRaises(ValueError),
            ):
                score.report("detail", folder, "test")
            detail.assert_not_called()
            self.assertTrue(score.report("detail", folder, "test")["checked"])
            detail.assert_called_once()
