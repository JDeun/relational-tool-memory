"""Checks for eight held-out standard library operations."""

import base64
import json
import math
import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_slotread_tools as tools


class SlotReadTools(unittest.TestCase):
    def test_unique_probes_and_identifying_responses(self):
        records, answers = tools.library()
        self.assertEqual(records.shape, (8, 3))
        self.assertEqual(answers.shape, (8, 3, 2))
        self.assertEqual((records.dtype.kind, answers.dtype.kind), ("U", "U"))
        self.assertEqual(len(set(records.flat)), 24)
        self.assertEqual(len(set(tools.DESCRIPTIONS)), 8)
        self.assertTrue((answers[..., 0] != answers[..., 1]).all())
        for i, j, k in np.ndindex(answers.shape):
            self.assertEqual(tools.call(i, k, j), (records[i, j], answers[i, j, k]))

    def test_disabled_and_enabled_operations(self):
        records, answers = tools.library()
        self.assertEqual(json.loads(answers[0, 0, 0]), ["Rose", "apple", "pear"])
        self.assertEqual(json.loads(answers[0, 0, 1]), ["apple", "pear", "Rose"])
        self.assertEqual(
            answers[1, 0].tolist(),
            ["2026-01-15T10:35:46", "2026-01-15T10:35:46.012400"],
        )
        self.assertEqual(answers[2, 1].tolist(), ["icons.tar.gz", "icons.tar"])
        for text, (off, on) in zip(records[3], answers[3], strict=True):
            self.assertEqual(base64.b64decode(off), bytes.fromhex(text))
            self.assertEqual(on, off.replace("+", "-").replace("/", "_"))
        self.assertEqual(answers[4, 1].tolist(), ["Hello, minJun!", "Hello, MINJUN!"])
        self.assertAlmostEqual(float(answers[5, 0, 0]), math.sqrt(8 / 3))
        self.assertEqual(float(answers[5, 0, 1]), 2.0)
        for text, (off, on) in zip(records[6], answers[6], strict=True):
            self.assertGreater(int(off), len(text))
            self.assertLess(int(on), len(text))
        np.testing.assert_array_equal(answers[7], [["false", "true"]] * 3)

    def test_replay_is_local_and_deterministic(self):
        baseline = tools.library()
        denied = AssertionError("Unexpected external access")
        with (
            patch("builtins.open", side_effect=denied),
            patch("io.open", side_effect=denied),
            patch("socket.socket", side_effect=denied),
        ):
            replay = tools.library()
        for a, b in zip(baseline, replay, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_invalid_probes(self):
        for args in (
            (-1, 0, 1),
            (8, 0, 0),
            (3, 2, 1),
            (4, -1, 2),
            (5, 0, 3),
            (7, 1, -1),
            (6, 1.0, 2),
        ):
            with self.assertRaises(ValueError):
                tools.call(*args)
        with (
            patch.object(tools, "call", return_value=("x", "y")),
            self.assertRaises(ValueError),
        ):
            tools.library()
