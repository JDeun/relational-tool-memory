"""Fixture integrity and the interpretation of each option."""

import json
import random
import unittest
from unittest.mock import patch
from urllib.parse import unquote

import numpy as np
import rtm_repair_canary_tools as tools


class CanaryTools(unittest.TestCase):
    def test_complete_distinguishable_pairs(self):
        records, answers = tools.library()
        self.assertEqual(len(set(tools.DESCRIPTIONS)), 8)
        self.assertEqual(records.shape, (8, 3))
        self.assertEqual(answers.shape, (8, 3, 2))
        self.assertEqual((records.dtype.kind, answers.dtype.kind), ("U", "U"))
        self.assertEqual(len(set(records.flat)), 24)
        self.assertTrue((answers[..., 0] != answers[..., 1]).all())
        for i, j, k in np.ndindex(answers.shape):
            self.assertEqual(tools.call(i, k, j), (records[i, j], answers[i, j, k]))

    def test_disabled_then_enabled(self):
        x, y = tools.library()
        self.assertEqual(y[0, 0].tolist(), ["orange-red-blue", "orange-orange-blue"])
        self.assertEqual(y[1].tolist(), [["8", "12"], ["-3", "13"], ["-4", "10"]])
        self.assertEqual(
            y[2].tolist(), [["3/8", "0.375"], ["-7/4", "-1.75"], ["15/32", "0.46875"]]
        )
        for j in range(3):
            off, on = y[3, j]
            self.assertTrue(off.endswith("...") and on.endswith("…"))
            self.assertLessEqual(max(len(off), len(on)), 12)
            off, on = y[4, j]
            self.assertIn("%2F", off)
            self.assertIn("/", on)
            self.assertEqual(unquote(off), x[4, j])
            self.assertEqual(unquote(on), x[4, j])
            off, on = [json.loads(v)["value"] for v in y[5, j]]
            self.assertIsInstance(off, float)
            self.assertIsInstance(on, str)
            self.assertEqual(off, float(on))
            values = json.loads(x[6, j])
            sums = [sum(values[:k]) for k in range(len(values) + 1)]
            self.assertEqual(json.loads(y[6, j, 0]), sums[1:])
            self.assertEqual(json.loads(y[6, j, 1]), sums)
            off, on = [json.loads(v) for v in y[7, j]]
            self.assertEqual((len(off), len(on)), (4, 4))
            self.assertEqual(len(set(off)), 4)
            self.assertLess(len(set(on)), 4)
            self.assertTrue(set(off + on).issubset(json.loads(x[7, j])))
        self.assertEqual(json.loads(y[5, 1, 1])["value"], "-2.50")

    def test_local_replay_and_random_state(self):
        state = random.getstate()
        denied = AssertionError("Unexpected external access")
        with (
            patch("builtins.open", side_effect=denied),
            patch("io.open", side_effect=denied),
            patch("socket.socket", side_effect=denied),
        ):
            expected = tools.library()
            replay = tools.library()
        self.assertEqual(random.getstate(), state)
        for a, b in zip(expected, replay, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_reject_invalid_indices_and_collisions(self):
        for args in (
            (-1, 0, 1),
            (8, 0, 1),
            (2, -1, 0),
            (1, 2, 1),
            (0, 1, -1),
            (3, 0, 3),
            (6, 1.0, 2),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                tools.call(*args)
        with (
            patch.object(tools, "call", return_value=("x", "same")),
            self.assertRaises(ValueError),
        ):
            tools.library()
        with (
            patch.object(tools, "call", side_effect=lambda i, j, k: ("x", str(j))),
            self.assertRaises(ValueError),
        ):
            tools.library()
