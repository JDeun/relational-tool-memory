"""Small mocked worlds only. No TIDE panel is collected."""

import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_tide_device as task


def _fixture(key, purpose, count):
    # h=3 (the third family member), p=1, fresh J=1, q=0, swap J=12.
    draws = {"old-mask": 2, "old-polarity": 1, "current-baseline/1": 1}
    value = draws.get(purpose, 0)
    assert 0 <= value < count
    return value


class TideTests(unittest.TestCase):
    def test_masks_and_splits(self):
        self.assertEqual(next(task.indices("train")), (0, 4, 0, 0))
        self.assertEqual(next(task.indices("validation")), (6, 5, 0, 0))
        for n in range(4, 8):
            xs = task.masks(n)
            self.assertEqual(len(set(xs)), 6)
            self.assertTrue(all(0 < u < (1 << n) - 1 for u in xs))
            self.assertTrue({1, n - 1} <= {u.bit_count() for u in xs})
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

    def test_prompts(self):
        with (
            patch.object(task, "_domains", return_value=((0,), (4,))),
            patch.object(task, "masks", return_value=(1, 14)),
        ):
            self.assertEqual(
                task.prompts("train"),
                [
                    "Tool Umber, input 0001, setting 1. Will it succeed?",
                    "도구 Umber, 입력 0001, 설정 1. 성공할까요?",
                    "Tool Umber, input 1110, setting 1. Will it succeed?",
                    "도구 Umber, 입력 1110, 설정 1. 성공할까요?",
                ],
            )

    @patch.object(task, "_draw", side_effect=_fixture)
    def test_observation_and_probes(self, draw):
        idx = (0, 4, 0, 0)
        ep = task.episode(*idx)
        self.assertEqual(set(ep), {"n", "x", "old", "anchor", "initial", "options"})
        self.assertEqual(ep["anchor"], [1, 0, 1])
        self.assertEqual([p[0][0] for p in ep["old"]], [0, 1, 2, 4, 8])
        self.assertEqual(ep["old"][1], [[1, 0, 0], [1, 1, 0]])
        self.assertEqual(ep["initial"], [[2, 0, 0], [2, 1, 0]])
        self.assertEqual(ep["options"], [0, 3, 4])
        self.assertEqual(task.probe(*idx, 1), [[3, 0, 0], [3, 1, 1]])
        draw.assert_any_call("0/4/0/0", "old-mask", 10)
        self.assertEqual(task.target(*idx), 1)

    @patch.object(task, "_draw", side_effect=_fixture)
    def test_latent_transitions_and_access(self, draw):
        for e, expected in enumerate(((3, 1), (3, 0), (1, 0), (12, 1))):
            world = task._World(0, 4, 0, e)
            self.assertEqual(world.old, (3, 1))
            self.assertEqual(world.current, expected)
            self.assertEqual(world.options, (0, 3, 4))
            with self.assertRaises(ValueError):
                world.observe(world.x, 1)
            with self.assertRaises(ValueError):
                world.observe(world.x, 1, old=True, scoring=True)
        draw.assert_any_call("0/4/0/3", "swap-mask", 1)

    def test_reject_overflow_draw(self):
        with patch.object(task.hashlib, "sha256") as sha:
            sha.return_value.digest.side_effect = [
                bytes([255]) * 32,
                bytes(31) + b"\x05",
            ]
            self.assertEqual(task._draw("mock", "purpose", 3), 2)
            self.assertEqual(sha.call_count, 2)
