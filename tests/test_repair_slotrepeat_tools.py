"""Independent checks for the replication operations and paired settings."""

import json
import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_slotrepeat_tools as tools


class SlotRepeatTools(unittest.TestCase):
    def test_identifying_probes_and_call_order(self):
        records, answers = tools.library()
        self.assertEqual(len(set(tools.DESCRIPTIONS)), 8)
        self.assertEqual(records.shape, (8, 3))
        self.assertEqual(answers.shape, (8, 3, 2))
        self.assertEqual((records.dtype.kind, answers.dtype.kind), ("U", "U"))
        self.assertEqual(len(set(records.flat)), 24)
        self.assertTrue((answers[..., 0] != answers[..., 1]).all())
        for i, j, k in np.ndindex(answers.shape):
            self.assertEqual(tools.call(i, k, j), (records[i, j], answers[i, j, k]))

    def test_disabled_and_enabled_operations(self):
        records, answers = tools.library()
        self.assertEqual(json.loads(answers[0, 2, 0]), ["red", ",yellow,green"])
        self.assertEqual(json.loads(answers[0, 2, 1]), ["red", "", "yellow", "green"])
        self.assertEqual(json.loads(answers[1, 1, 0]), [10, 20, 30, 40, 50])
        self.assertEqual(json.loads(answers[1, 1, 1]), [10, 30, 50])
        self.assertEqual(answers[2, 0].tolist(), ["2024-02-29", "2024/02/29"])
        for text, (off, on) in zip(records[3], answers[3], strict=True):
            items = json.loads(text)
            self.assertEqual(
                json.loads(off),
                [[x, y] for i, x in enumerate(items) for y in items[i + 1 :]],
            )
            self.assertEqual(
                json.loads(on), [[x, y] for x in items for y in items if x != y]
            )
        self.assertEqual(
            answers[4].tolist(), [["12.3", "12.35"], ["-3.9", "-3.87"], ["0.1", "0.15"]]
        )
        self.assertEqual(answers[5, 1].tolist(), ["album", "/srv/media/album"])
        self.assertEqual(answers[6].tolist(), [["4", "5"], ["3", "9"], ["10", "12"]])
        self.assertEqual(json.loads(answers[7, 0, 0]), [["oak", 3]])
        self.assertEqual(json.loads(answers[7, 0, 1]), [["oak", 3], ["ash", 2]])

    def test_replay_is_local_and_deterministic(self):
        expected = tools.library()
        denied = AssertionError("Unexpected external access")
        with (
            patch("builtins.open", side_effect=denied),
            patch("io.open", side_effect=denied),
            patch("socket.socket", side_effect=denied),
        ):
            replay = tools.library()
        for a, b in zip(expected, replay, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_invalid_indices_and_collisions(self):
        for args in (
            (-1, 0, 1),
            (8, 0, 0),
            (3, 2, 1),
            (4, -1, 2),
            (5, 0, 3),
            (7, 1, -1),
            (6, 1.0, 2),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                tools.call(*args)
        with (
            patch.object(tools, "call", return_value=("x", "equal")),
            self.assertRaises(ValueError),
        ):
            tools.library()
        with (
            patch.object(tools, "call", side_effect=lambda t, e, s: ("x", str(e))),
            self.assertRaises(ValueError),
        ):
            tools.library()
