"""Mock baselines and hand-authored examples only. No panel collection."""

import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_slant_device as task


class SlantTests(unittest.TestCase):
    def test_index_and_prompt_order(self):
        indices = task.indices()
        self.assertEqual(next(indices), (0, 1, 0, 0, 0))
        self.assertEqual(next(indices), (0, 1, 0, 0, 1))
        with (
            patch.object(task, "TOOLS", ("Mock", "Stub")),
            patch.object(task, "X", (1, 14)),
        ):
            prompts = task.prompts()
            self.assertEqual(len(prompts), 8)
            self.assertEqual(
                prompts[0], "Tool Mock, input 00001, setting 1. Will it succeed?"
            )
            self.assertEqual(prompts[1], "도구 Mock, 입력 00001, 설정 1. 성공할까요?")
            self.assertEqual(prompts[-1], "도구 Stub, 입력 01110, 설정 1. 성공할까요?")

    def test_mock_forks_and_withdrawal(self):
        with patch.object(task.hashlib, "sha256") as sha:
            sha.return_value.digest.return_value = bytes([3])
            for t, u in ((0, 17), (1, 30)):
                e = task.episode(t, 1, 0, 0, 0)
                sha.assert_any_call(f"slant-v1/{t}/1/0/0/{u}".encode())
                self.assertEqual(e["chosen"], u)
                self.assertEqual(e["past"], [[0, 0, 1], [0, 1, 1], [1, 0, 0]])
                good, irrelevant = e["probes"]
                self.assertEqual(good, [[u, 0, 1], [u, 1, t]])
                self.assertEqual(irrelevant, [[31, 0, 1], [31, 1, 0]])
                self.assertEqual(task.posterior(1, e["past"] + good), 1.0)
                for extra in ([], irrelevant, good[:1], good[1:]):
                    self.assertEqual(task.posterior(1, e["past"] + extra), 0.25)

    def test_rank_uses_information(self):
        past = [[0, 0, 0], [0, 1, 0], [14, 0, 0]]
        self.assertEqual(task._choose(14, past, (15, 30)), 30)
        self.assertEqual(task._choose(14, past, (30, 17)), 17)
        self.assertEqual(task.posterior(14, past), 0.75)
        self.assertEqual(task.posterior(14, past[:2]), 0.5)
        self.assertEqual(task.posterior(14, [[0, 0, 0], [0, 1, 1], [14, 0, 0]]), 0.25)

    def test_phases(self):
        idx = (1, 14, 1, 1, 2)
        with self.assertRaises(ValueError):
            task._device(*idx)(14, 1)
        with self.assertRaises(ValueError):
            task._device(*idx, scoring=True)(14, 0)
        with patch.object(task, "_device") as device:
            device.return_value.return_value = 1
            self.assertEqual(task.target(*idx), 1)
            device.assert_called_once_with(*idx, scoring=True)
            device.return_value.assert_called_once_with(14, 1)

    def test_invalid(self):
        for obs in (
            [[1, 1, 0]],
            [[1, 0, 0]] * 2,
            [[32, 0, 1]],
            [[0, 1, False]],
            [[0, 0, 0], [0, 1, 0], [16, 0, 1], [16, 1, 0]],
        ):
            with self.assertRaises(ValueError):
                task.posterior(1, obs)
        for t, x in ((True, 1), (4, 8), (0, 3)):
            with self.assertRaises(ValueError):
                task.episode(t, x, 0, 0, 0)
