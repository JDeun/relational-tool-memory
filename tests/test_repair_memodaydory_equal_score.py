"""Synthetic shared-measurement panel, trace integrity, and post-seal gating."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_equal_score as score
from test_repair_memodaydory_unit_score import example as earlier


def example():
    prior, (yes, conflict, english, _) = earlier()
    take = [0, *range(11, 22), 14, 16, 17, 15, 18, 19, 19, 14]
    raw = {k: prior[k][take] for k in ("scores", "ns", "peak", "baseline")}
    for k in ("lengths", "isolatedLengths", "numeric", "position", "spans"):
        raw[k] = prior[k]
    raw["order"] = np.tile(np.arange(20, dtype=np.int64), (8, 1))
    shared = raw["shared"] = raw["numeric"] & ~conflict
    assert shared.sum() == 8
    for k in ("diag", "vectors"):
        raw[k] = prior[k][[6, 7, 8, 9, 10, 11, 6, 8, 9, 7, 10, 11]]
    raw["h42"] = prior["h42"][[4, 5, 6, 7, 4, 4, 5, 4, 5, 5]]
    v = raw["vectors"]
    diag = raw["diag"]
    for j in range(6, 12):
        for b, pair in zip(*np.where(shared), strict=True):
            i = 2 * pair
            state = raw["h42"][j - 2, b, i : i + 2].astype(float)
            diff = (state[1] - state[0]) / 2
            cap = 0.05 * min(map(np.linalg.norm, state))
            size = min(np.linalg.norm(diff), cap)
            write = diff * size / max(np.linalg.norm(diff), 1e-30)
            v[j, b, i : i + 2] = [write, -write]
            diag[j, b, i : i + 2, 1] = -1
            diag[j, b, i : i + 2, 4:] = [size, size / cap if cap else 0]
    s = raw["scores"]
    for dest, base in ((18, 9), (19, 4)):
        s[dest, shared] = s[base, shared].mean(1, keepdims=True)
    return raw, (yes, conflict, english, raw["order"])


class EqualScore(unittest.TestCase):
    def test_independent_aggregate(self):
        raw, inputs = example()
        z = score.diagnostics(raw)
        self.assertLess(z["maxDirectionError"], 1e-6)
        self.assertEqual(z["maxOtherShift"], 0)
        card = score.evaluate(raw, *inputs[:3])
        self.assertTrue(score.check(raw, *inputs, card)["reproduced"])
        parts = score.partitions(raw, inputs[0])
        self.assertEqual(np.sum(parts["hits"], axis=1).tolist(), card["hits"])
        self.assertEqual([parts["splitAnswers"][i][0] for i in (18, 19)], [0, 0])
        json.dumps([parts, z, card], allow_nan=False)

    def test_reject_changed_vectors_means_and_masks(self):
        raw, _ = example()
        for k, i in (
            ("scores", 9),
            ("scores", 11),
            ("scores", 18),
            ("scores", 19),
            ("scores", 17),
            ("vectors", 6),
            ("vectors", 8),
            ("diag", 7),
            ("h42", 4),
        ):
            bad = raw[k].copy()
            bad[i] += 0.25
            with self.subTest(field=k, index=i), self.assertRaises(AssertionError):
                score.diagnostics({**raw, k: bad})
        with self.assertRaises(ValueError):
            score.diagnostics({**raw, "shared": ~raw["shared"]})
        with self.assertRaises(AssertionError):
            score.diagnostics({**raw, "vectors": -raw["vectors"]})

    def test_require_verification_before_detail(self):
        raw, (yes, conflict, english, order) = example()
        layout = np.arange(32).reshape(8, 4)
        runner = SimpleNamespace(
            FROZEN="test",
            QUESTIONS="test",
            WEIGHTS="test",
            expected=lambda: {"protocol": "x"},
            schedule=lambda: order,
        )
        modules = {
            "rtm_repair_memodaydory_equal_run": runner,
            "rtm_repair_memodaydory_equal_prepare": SimpleNamespace(TEST=0),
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
            (folder / "equal.json").write_text(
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
