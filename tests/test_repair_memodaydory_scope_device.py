"""Toy draws only. No SCOPE observations are collected."""

import unittest
from unittest.mock import call, patch

import rtm_repair_memodaydory_scope_device as task


def _fixture(key, purpose, count):
    return {
        "baseline/99": 1,
        "baseline/0": 1,
        "effect/0": 2,
        "effect/1": 4,
        "error/1": 1,
    }.get(purpose, 0)


class ScopeTests(unittest.TestCase):
    def test_rejection(self):
        with patch.object(task.hashlib, "sha256") as sha:
            sha.return_value.digest.side_effect = [
                bytes([255]) * 32,
                bytes(31) + bytes([6]),
            ]
            self.assertEqual(task._draw("toy", "effect/0", 7), 6)
            sha.assert_called_with(b"scope-v1/toy/effect/0/1")

    def test_dimensions(self):
        idx = task.indices("train")
        self.assertEqual(next(idx), (0, 0, 0))
        self.assertEqual(next(idx), (0, 0, 2))
        self.assertEqual(next(task.indices("validation")), (8, 0, 1))
        with self.assertRaises(ValueError):
            task.indices("test")
        for idx in (
            (-1, 0, 0),
            (0, 1, 0),
            (8, 0, 0),
            (16, 0, 1),
            (1, 6, 0),
            (1, False, 0),
        ):
            with self.assertRaises(ValueError):
                task.episode(*idx)
        for arm in (-1, True, 2):
            for func in (task.probe, task.target):
                with self.assertRaises(ValueError):
                    func(0, 2, 4, arm)

    @patch.object(task, "_draw", side_effect=_fixture)
    def test_history_only(self, draw):
        row = task.episode(8, 2, 3)
        self.assertEqual(set(row), {"old", "anchor"})
        self.assertEqual(row["anchor"], [99, 0, 1])
        self.assertEqual(row["old"][0][0], [[0, 0, 1], [0, 1, 0]])
        for arm, lane in enumerate(row["old"]):
            self.assertEqual(
                [pair[0][0] for pair in lane], list(range(arm * 5, arm * 5 + 5))
            )
            self.assertEqual(sum(a[2] ^ b[2] for a, b in lane), arm + 2)
            draw.assert_any_call("8/2/3", f"archive/{arm}", 10)
        self.assertFalse(
            any(
                c.args[1].startswith(("effect/", "error/")) for c in draw.call_args_list
            )
        )

    @patch.object(task, "_draw", side_effect=_fixture)
    def test_one_lane_one_error(self, draw):
        self.assertEqual(task.probe(8, 2, 3, 0), [[10, 0, 0], [10, 1, 0]])
        self.assertEqual(
            draw.call_args_list,
            [
                call("8/2/3", "effect/0", 7),
                call("8/2/3", "error/0", 5),
                call("8/2/3", "baseline/10", 2),
            ],
        )
        self.assertEqual(task.probe(8, 2, 3, 1), [[11, 0, 0], [11, 1, 0]])
        draw.reset_mock()
        self.assertEqual(task.target(8, 2, 3, 0), 0)
        self.assertEqual(task.target(8, 2, 3, 1), 1)
        self.assertFalse(
            any(c.args[1].startswith("error/") for c in draw.call_args_list)
        )

    def test_effect_probabilities(self):
        for count in (0, 2, 5):
            with patch.object(task, "_draw", side_effect=range(7)):
                self.assertEqual(
                    sum(task._effect("toy", 0, count) for _ in range(7)), count + 1
                )

    def test_template_order(self):
        with patch.object(task, "_domain", return_value=((0,), 0)):
            train = task.prompts("train")
            valid = task.prompts("validation")
        self.assertEqual(len(train), 12)
        self.assertEqual(len(valid), 12)
        self.assertTrue({v[2] for v in train}.isdisjoint(v[2] for v in valid))
        for row in (train, valid):
            for en, ko in zip(row[::2], row[1::2], strict=True):
                self.assertEqual(en[:2], ["Tool Aven. A Local", " B Remote"])
                self.assertEqual(ko[:2], ["도구 Aven. A 로컬", " B 원격"])
        self.assertIn("local host", train[0][2])
        self.assertIn("원격", train[3][2])
        self.assertTrue(train[8][2].startswith("\nIgnore remote"))
        self.assertTrue(valid[11][2].endswith("외부 서버에서 실행하세요."))
        self.assertEqual(len(task.general()), 8)
