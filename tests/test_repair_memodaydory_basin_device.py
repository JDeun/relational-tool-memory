"""BASIN tests use artificial draws and tiny fixtures. No panel collection."""

import unittest
from collections import Counter
from unittest.mock import patch

import rtm_repair_memodaydory_basin_device as task


def _fixture(key, purpose, count):
    # Old rule (3,1), main keep, first support invert, remaining support keep.
    if purpose == "old-mask":
        return 2
    if purpose == "old-polarity":
        return 1
    if purpose == "mode":
        return int(key.endswith("/support/0"))
    if purpose == "current-baseline/1":
        return int(key.endswith(("/main", "/support/1")))
    return 0


class BasinTests(unittest.TestCase):
    def test_domain_and_exact_rejection(self):
        with patch.object(task.hashlib, "sha256") as sha:
            sha.return_value.digest.side_effect = [
                bytes([255]) * 32,
                bytes(31) + b"\x09",
            ]
            self.assertEqual(task._draw("toy/main", "mode", 10), 9)
            self.assertEqual(sha.call_count, 2)
            sha.assert_called_with(b"basin-v1/toy/main/mode/1")

    def test_transition_weights(self):
        family = [1, 2, 3, 4, 5, 6, 8, 9, 10, 12]
        outcomes = [(3, 1), (3, 0), (1, 0), (12, 1)]
        for dominant in range(4):
            for weight in (5, 7):
                counts = Counter()
                for ticket in range(weight + 3):

                    def draws(key, purpose, count, ticket=ticket, weight=weight):
                        if purpose == "mode":
                            self.assertEqual(count, weight + 3)
                            return ticket
                        return _fixture(key, purpose, count)

                    with patch.object(task, "_draw", side_effect=draws):
                        old, new = task._transition("toy", family, dominant, weight)
                    self.assertEqual(old, (3, 1))
                    counts[new] += 1
                self.assertEqual(
                    [counts[v] for v in outcomes],
                    [weight if mode == dominant else 1 for mode in range(4)],
                )

    @patch.object(task, "_draw", side_effect=_fixture)
    def test_basis_encoding_and_namespaces(self, draw):
        idx = (0, 4, 0, 3)
        row = task.episode(*idx)
        self.assertEqual(
            set(row), {"n", "x", "old", "anchor", "initial", "options", "support"}
        )
        self.assertEqual(row["anchor"], [1, 0, 1])
        self.assertEqual(row["old"][1], [[1, 0, 0], [1, 1, 0]])
        self.assertEqual(row["initial"], [[2, 0, 0], [2, 1, 0]])
        self.assertEqual(row["options"], [0, 3, 4])
        self.assertEqual(len(row["support"]), 8)
        self.assertEqual(row["support"][0], ["0100000101", "0001010000"])
        self.assertEqual(row["support"][1], ["0100000101", "0111000101"])
        self.assertEqual(row["support"][2], ["0100000101", "0100000101"])
        for prefix in ("main", *(f"support/{i}" for i in range(8))):
            key = "0/4/0/3/" + prefix
            draw.assert_any_call(key, "mode", 10)
            draw.assert_any_call(key, "old-mask", 10)
            draw.assert_any_call(key, "old-baseline/1", 2)
            draw.assert_any_call(key, "current-baseline/1", 2)

    @patch.object(task, "_draw", side_effect=_fixture)
    def test_validation_and_phase_guard(self, draw):
        idx = (6, 5, 0, 0)
        self.assertEqual(task.probe(*idx, 1), [[3, 0, 0], [3, 1, 1]])
        self.assertEqual(task.target(*idx), 1)
        draw.assert_any_call("6/5/0/0/main", "mode", 8)
        self.assertFalse(any("support" in c.args[0] for c in draw.call_args_list))
        world = task._World(*idx)
        with self.assertRaises(ValueError):
            world.observe(world.x, 1)
        with self.assertRaises(ValueError):
            world.observe(world.x, 1, old=True, scoring=True)

    def test_splits_and_prompts(self):
        self.assertEqual(next(task.indices("train")), (0, 4, 0, 0))
        self.assertEqual(next(task.indices("validation")), (6, 5, 0, 0))
        self.assertEqual(task.masks(4), (1, 3, 5, 10, 12, 14))
        with (
            patch.object(task, "_domains", return_value=((0,), (4,))),
            patch.object(task, "masks", return_value=(1,)),
        ):
            self.assertEqual(
                task.prompts("train"),
                [
                    "Tool Alder, input 0001, setting 1. Will it succeed?",
                    "도구 Alder, 입력 0001, 설정 1. 성공할까요?",
                ],
            )
        for idx in (
            (0, 5, 0, 0),
            (6, 4, 0, 0),
            (10, 5, 0, 1),
            (1, 6, 6, 1),
            (0, 6, 0, 12),
            (False, 4, 1, 0),
        ):
            with self.assertRaises(ValueError):
                task.episode(*idx)
        with self.assertRaises(ValueError):
            task.indices("test")
        with self.assertRaises(ValueError):
            task.probe(0, 4, 1, 0, 3)
