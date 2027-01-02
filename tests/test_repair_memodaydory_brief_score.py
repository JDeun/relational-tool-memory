"""Synthetic short formula panel, trace integrity, and post-seal gating."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_brief_score as score
from test_repair_memodaydory_equal_score import example as earlier


def example():
    prior, (yes, conflict, english, _) = earlier()
    take = [0, 1] + [2, 3, 4, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18] * 2
    take.extend(take[j] for j in (2, 7, 15, 20))
    raw = {k: prior[k][take] for k in ("scores", "ns", "peak", "baseline")}
    for k in ("lengths", "isolatedLengths", "numeric", "position", "spans"):
        raw[k] = prior[k]
    raw["order"] = np.tile(np.arange(32, dtype=np.int64), (8, 1))
    shared = raw["shared"] = prior["shared"].copy()
    assert shared.sum() == 8
    raw["briefLengths"] = raw["isolatedLengths"][1] + raw["numeric"].repeat(2, axis=1)
    raw["formulaLengths"] = raw["isolatedLengths"][1] + 3 * raw["numeric"].repeat(
        2, axis=1
    )
    for k in ("diag", "vectors"):
        raw[k] = prior[k][[0, 4, 5, 6, 7, 8, 9, 10, 11] * 2]
    raw["h42"] = prior["h42"][[2, 3, 4, 5, 6, 7, 8, 9] * 2]
    s = raw["scores"]
    for dest, base in ((14, 6), (27, 19)):
        s[dest] = np.where(shared[..., None], s[base].mean(-1, keepdims=True), s[base])
    for i, j in enumerate((2, 7, 15, 20), 28):
        s[i] = s[j] + np.float32(0.8)
    return raw, (yes, conflict, english, raw["order"])


class BriefScore(unittest.TestCase):
    def test_independent_aggregate(self):
        raw, inputs = example()
        z = score.diagnostics(raw)
        for trace in z["blocks"]:
            self.assertLess(trace["maxDirectionError"], 1e-6)
            self.assertEqual(trace["maxOtherShift"], 0)
        self.assertEqual(z["changedNonNumeric"], [0] * 13)
        self.assertEqual(z["formulaTokens"], z["singleTokens"][1] + 96)
        self.assertEqual(z["briefTokens"], z["singleTokens"][1] + 32)
        card = score.evaluate(raw, *inputs[:3])
        self.assertTrue(score.check(raw, *inputs, card)["reproduced"])
        parts = score.partitions(raw, inputs[0])
        self.assertEqual(np.sum(parts["hits"], axis=1).tolist(), card["hits"])
        self.assertEqual([parts["splitAnswers"][i][0] for i in (14, 27)], [0, 0])
        self.assertEqual(np.sum(parts["fixedByBrief"]), 0)
        self.assertEqual(np.sum(parts["lostByBrief"]), 0)
        self.assertFalse(card["improved"])
        self.assertFalse(card["superior"])
        json.dumps([parts, z, card], allow_nan=False)

    def test_reject_changed_vectors_means_and_masks(self):
        raw, _ = example()
        for k, i in (
            ("scores", 6),
            ("scores", 8),
            ("scores", 14),
            ("scores", 19),
            ("scores", 21),
            ("scores", 25),
            ("scores", 26),
            ("scores", 27),
            ("vectors", 3),
            ("vectors", 12),
            ("diag", 7),
            ("diag", 14),
            ("h42", 4),
            ("h42", 13),
        ):
            bad = raw[k].copy()
            bad[i] += 0.25
            with (
                self.subTest(field=k, index=i),
                self.assertRaises((ValueError, AssertionError)),
            ):
                score.diagnostics({**raw, k: bad})
        with self.assertRaises(ValueError):
            score.diagnostics(
                {**raw, "formulaLengths": raw["isolatedLengths"][1].copy()}
            )
        with self.assertRaises(ValueError):
            score.diagnostics({**raw, "shared": ~raw["shared"]})
        with self.assertRaises(AssertionError):
            score.diagnostics({**raw, "vectors": -raw["vectors"]})

    def test_shift_and_rank_boundaries(self):
        raw, (yes, c, _, _) = example()
        s = raw["scores"]
        target = s[21]
        target[:] = np.where(yes, 1, -1)
        s[2] = target - 1
        s[7] = 0
        s[15] = -target
        report = score.rank_and_bias(raw, yes)
        cuts = report["uniformShiftToCandidate"]
        self.assertEqual(
            cuts["2"], {"possible": True, "lowerOpen": 0.0, "upperClosed": 2.0}
        )
        self.assertFalse(cuts["7"]["possible"])
        self.assertFalse(cuts["15"]["possible"])
        for name, m in (("numeric", raw["numeric"]), ("other", ~raw["numeric"])):
            k = int((m & c).sum())
            self.assertEqual(report["pairedOrder"][name][2], [k, 0, 0])
            self.assertEqual(report["pairedOrder"][name][7], [0, k, 0])
            self.assertEqual(report["pairedOrder"][name][15], [0, 0, k])
        for val in (0, 1):
            target.fill(val)
            self.assertTrue(
                score.rank_and_bias(raw, yes)["uniformShiftToCandidate"]["7"][
                    "possible"
                ]
            )

    def test_modified_short_or_shifted(self):
        raw, _ = example()
        with self.assertRaisesRegex(ValueError, "short"):
            score.diagnostics({**raw, "briefLengths": raw["formulaLengths"]})
        raw["scores"][31, 1, 1, 0] += 0.1
        with self.assertRaisesRegex(ValueError, "shift"):
            score.diagnostics(raw)

    def test_require_verification_before_detail(self):
        raw, (yes, conflict, english, order) = example()
        layout = np.zeros((8, 4), np.int64)
        for val in (False, True):
            layout[raw["numeric"] == val] = np.arange(32)[
                (np.arange(32) // 2 % 2 == 0) == val
            ]
        runner = SimpleNamespace(
            FROZEN="test",
            QUESTIONS="test",
            WEIGHTS="test",
            expected=lambda: {"protocol": "x"},
            schedule=lambda: order,
        )
        modules = {
            "rtm_repair_memodaydory_brief_run": runner,
            "rtm_repair_memodaydory_brief_prepare": SimpleNamespace(TEST=0),
            "rtm_repair_memodaydory_mistake_prepare": SimpleNamespace(
                design=lambda _: (None, layout),
                targets=lambda _: (yes, conflict, english),
            ),
        }
        with (
            TemporaryDirectory() as d,
            patch.dict(sys.modules, modules),
            patch.object(score.io, "sha", return_value="test"),
            patch.object(score.io, "load", return_value=raw),
        ):
            folder = Path(d)
            (folder / "brief.json").write_text(
                json.dumps({"protocol": "x", "torch": "test"})
            )
            rows = [
                (
                    "Longer than 2 h?" if num else "Open?",
                    "123 min",
                    "123 min" if same else "117 min",
                )
                for num, same in zip(
                    raw["numeric"].ravel(), raw["shared"].ravel(), strict=True
                )
            ]
            np.savez(folder / "questions.npz", text=np.asarray(rows))
            first = score.report("score", folder, "test")
            (folder / "scores.json").write_text(json.dumps(first))
            checked = score.report("verify", folder, "test")
            (folder / "check.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "independent"):
                score.report("detail", folder, "test")
            (folder / "check.json").write_text(json.dumps(checked))
            with patch.object(score, "detail", return_value={"ok": True}):
                self.assertTrue(score.report("detail", folder, "test")["ok"])
            np.savez(
                folder / "questions.npz",
                text=np.asarray([("Same?", "1 s", "2 s")] * 32),
            )
            with self.assertRaisesRegex(ValueError, "Shared quantities"):
                score.report("score", folder, "test")
