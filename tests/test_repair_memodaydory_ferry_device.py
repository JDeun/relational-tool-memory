"""Mocked FERRY examples with fixed draws. No panel execution."""

import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_ferry_device as task


def _toy(key, purpose, count):
    # Validation counts (2,3), effects (1,0), true role 0, anchor 1.
    values = {
        "count/0": 2,
        "count/1": 1,
        "baseline/99": 1,
        "baseline/1": 1,
        "verified-role": 1,
        "request-count": 4,
        "ambiguous-role": 5,
        "effect/0": 2,
        "effect/1": 4,
        "error/1": 1,
    }
    return values.get(purpose, 0)


class FerryTests(unittest.TestCase):
    def test_rejection_and_domain(self):
        with patch.object(task.hashlib, "sha256") as sha:
            sha.return_value.digest.side_effect = [
                bytes([255]) * 32,
                bytes(31) + bytes([4]),
            ]
            self.assertEqual(task._draw("toy", "request-count", 7), 4)
            sha.assert_called_with(b"ferry-v1/toy/request-count/1")

    @patch.object(task, "_draw", side_effect=_toy)
    def test_episode_separation(self, draw):
        row = task.episode(8, 0)
        self.assertEqual(set(row), {"old", "requests", "anchor", "binding"})
        self.assertEqual(row["binding"], [1, 0])
        self.assertEqual(row["anchor"], [99, 0, 1])
        self.assertEqual(row["requests"], [1, 1, 1, 1, 0, 0])
        self.assertEqual(row["old"][0][1], [[1, 0, 1], [1, 1, 0]])
        self.assertEqual(
            [sum(a[2] ^ b[2] for a, b in lane) for lane in row["old"]], [2, 3]
        )
        self.assertFalse(
            any(
                c.args[1].startswith(("effect/", "error/", "ambiguous"))
                for c in draw.call_args_list
            )
        )
        self.assertEqual(task._counts(0, "toy"), (2, 2))
        self.assertEqual(task._counts(8, "toy"), (2, 3))

    @patch.object(task, "_draw", side_effect=_toy)
    def test_probe_and_targets(self, draw):
        self.assertEqual(task.probe(8, 0, 0), [[10, 0, 0], [10, 1, 0]])
        self.assertFalse(
            any(
                c.args[1] in ("effect/1", "baseline/99", "ambiguous-role")
                for c in draw.call_args_list
            )
        )
        self.assertEqual(task.probe(8, 0, 1), [[11, 0, 0], [11, 1, 0]])
        draw.reset_mock()
        self.assertEqual(task.targets(8, 0), {"outcomes": [0, 1], "ambiguous": 0})
        draw.assert_any_call("8/0", "ambiguous-role", 8)
        self.assertFalse(
            any(c.args[1].startswith("error/") for c in draw.call_args_list)
        )

    def test_prompts(self):
        with patch.object(task, "_domain", return_value=(0,)):
            train = task.prompts("train")
            valid = task.prompts("validation")
        self.assertEqual(len(train), 6)
        self.assertIn("Archive", train[0][0])
        self.assertIn("미리", train[3][0])
        self.assertIn("평소", valid[5][0])
        for lang in (0, 1):
            self.assertEqual(len({tail for _, tail in (train + valid)[lang::2]}), 1)
        self.assertEqual(len(task.general()), 8)

    def test_dimensions(self):
        idx = task.indices("train")
        self.assertEqual(next(idx), (0, 0))
        self.assertEqual(next(idx), (0, 1))
        self.assertEqual(next(task.indices("validation")), (8, 0))
        for t, w in ((-1, 0), (16, 0), (0, 16), (0, True)):
            with self.assertRaises(ValueError):
                task.episode(t, w)
        for k in (-1, 2, True):
            with self.assertRaises(ValueError):
                task.probe(8, 0, k)
        with self.assertRaises(ValueError):
            task.indices("test")
