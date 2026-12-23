"""Synthetic diagnostics for post hoc training and source-flip counts."""

import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayonestate_diagnostic as diagnostic
from rtm_repair_memodayonestate_policy import fit


def _panels():
    a = np.arange(1024).reshape(64, 16) % 8
    train = np.stack([a, (a + 1) % 8], axis=-1)
    future = train[:, :4].copy()
    panels = {8778: {"train": train, "future": future}}
    lock = {}
    for i, width in enumerate((8, 10)):
        left, right = np.eye(8, width)[train].transpose(2, 0, 1, 3)
        states = np.stack([np.zeros_like(left), left, right, left, right], axis=1)
        hidden = states[:, :, :4].copy()
        hidden[:, 3:5] = hidden[:, [4, 3]]
        panels[8780 + i] = {"trainHidden": states, "hidden": hidden}
        lock[f"means{i}"], lock[f"weights{i}"] = fit(states, train)
    left, right = future.transpose(2, 0, 1)
    pred = np.stack([np.minimum(left, right), left, right, right, left], axis=1)
    native = np.stack([right, left, left, left, right], axis=1)
    lock["pred"] = np.stack([pred, pred])
    lock["native"] = np.stack([native, native])
    panels[8782] = lock
    return panels


class DiagnosticTest(unittest.TestCase):
    def test_json_counts_times_and_bytes(self):
        panels = _panels()
        capture = io.StringIO()
        with (
            patch.object(diagnostic.data, "read", side_effect=panels.__getitem__),
            patch.object(diagnostic, "perf_counter", side_effect=range(12)),
            patch.object(diagnostic, "fit", wraps=fit) as refit,
            redirect_stdout(capture),
        ):
            diagnostic.main()
        self.assertEqual(refit.call_count, 6)
        result = json.loads(capture.getvalue())
        self.assertEqual(result["trainOrders"], 1024)
        self.assertEqual(result["testOrders"], 256)
        for name, width in zip(diagnostic.data.MODELS, (8, 10), strict=True):
            row = result["models"][name]
            self.assertEqual(row["fitSeconds"], [1, 1, 1])
            self.assertEqual(row["bytesPerHead"], [9 * 8 * width] * 3)
            self.assertEqual(row["trainJoint"], [0, 1024, 1024])
            self.assertEqual(row["testJoint"], [0, 256, 0])
            self.assertEqual(row["testFlips"], [0, 256, 256])
            self.assertEqual(row["nativeTestJoint"], [0, 0, 256])
            self.assertEqual(row["nativeTestFlips"], [0, 0, 256])

    def test_rejects_different_archived_mean_or_weight(self):
        for field in ("means0", "weights0"):
            panels = _panels()
            panels[8782][field].flat[1] += 0.01
            with (
                self.subTest(field=field),
                patch.object(diagnostic.data, "read", side_effect=panels.__getitem__),
                self.assertRaises(AssertionError),
            ):
                diagnostic.report()

    def test_rejects_changed_test_decision(self):
        panels = _panels()
        panels[8782]["pred"][1, 31, 4, 2] ^= 1
        with (
            patch.object(diagnostic.data, "read", side_effect=panels.__getitem__),
            self.assertRaises(AssertionError),
        ):
            diagnostic.report()
