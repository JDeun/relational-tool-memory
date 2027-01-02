"""CPU checks for six writes per task and the full paired capture layout."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import rtm_repair_memodayimpact_run as live
import torch
from test_repair_memodayplatform_text import Tokenizer
from test_repair_memodaythin_run import Fake


class ImpactRunTest(unittest.TestCase):
    def setUp(self):
        self.tail = SimpleNamespace(net=Fake())
        self.tok = Tokenizer()
        self.obs = {
            "questions": ["q"] * 64,
            "reports": np.tile(["one", "two"], (64, 4, 1)),
            "symbols": [["C", "D"]] * 32,
            "weights": np.array([0.75, 0.625, 0.875]),
        }
        self.probs = [0.25, 0.75, 0.375, 0.625, 0.125, 0.875]

    def test_trials_real_cpu_hooks_and_restoration(self):
        def mid(x, lang):
            return torch.tensor([0.01, -1.0])

        def final(x, lang):
            return x @ torch.arange(32, dtype=torch.float)

        writes = []

        class Recording(live.Binding):
            def write(self, task, p):
                writes.append((task, p))
                super().write(task, p)

        with patch.object(live, "Binding", Recording):
            trials, plain = live.trials(
                self.tail, self.tok, (mid, final), self.obs, 5, "cpu"
            )
        self.assertEqual(writes, [(t, p) for t in range(2) for p in [*self.probs, 0.5]])
        self.assertEqual(trials.shape, (2, 6, 4, 7))
        self.assertEqual(plain.shape, (2, 4, 2))
        for k, p in enumerate(self.probs):
            np.testing.assert_array_equal(trials[:, k, :, 1], p)
            np.testing.assert_array_equal(trials[:, k, :, 2], p < 0.5)
            np.testing.assert_array_equal(trials[:, k, :, 6], plain[..., 1])
            if p > 0.5:
                np.testing.assert_array_equal(trials[:, k, :, 5:], plain)
            else:
                self.assertTrue(np.all(trials[:, k, :, 5] != plain[..., 0]))

    def test_persistent_or_cross_address_write_rejected(self):
        def unused(*args, **kwargs):
            return [0] * 7, 0, None

        class Corrupt(live.Binding):
            def write(self, task, p):
                super().write(task, p)
                if p == 0.5:
                    super().write(1 - task, 0.75)

        with (
            patch.object(live, "Binding", Corrupt),
            patch.object(live, "response", unused),
            self.assertRaisesRegex(ValueError, "inactive address"),
        ):
            live.trials(self.tail, self.tok, None, self.obs, 0, "cpu")

    def test_collect_orders_tasks_and_cases_without_allocation(self):
        for k, field in enumerate(
            ("midMean", "midScale", "midCoef", "mean", "scale", "coef")
        ):
            self.obs["test_" + field] = k
        meter = object()
        cuda = Mock()
        cuda.memory_allocated.return_value = 101
        cuda.max_memory_allocated.return_value = 808

        def reader(fields, device):
            return tuple(fields[key] for key in ("mean", "scale", "coef"))

        def response(tail, tok, heads, obs, i, j, k, device, *, memory):
            self.assertEqual(heads, [(0, 1, 2), (3, 4, 5)])
            self.assertIn(k, (3, 4))
            t = i // 32
            self.assertEqual(float(memory(1 - t)), 0.5)
            p = float(memory(t))
            self.assertEqual(k == 4, p == 0.5)
            n = i * 4 + j
            return [n + p, p, int(p > 0.5), n, -n, n + 2, n + 3], 0, None

        with (
            patch.object(live, "Reader", reader),
            patch.object(live, "response", response),
            patch.object(live, "_gpu", return_value=(cuda, meter)),
            patch.object(live, "_energy", side_effect=[39, 55]),
            patch("builtins.print"),
        ):
            out = live.collect("test", self.tail, self.tok, self.obs, object(), "cuda")
        n = np.arange(256).reshape(64, 4)
        np.testing.assert_array_equal(out["plain"], np.stack((n + 2, n + 3), -1))
        for key in ("Score", "P", "Gate", "A", "B", "Left", "Right"):
            self.assertEqual(out["intervention" + key].shape, (6, 64, 4))
        for case, p in enumerate(self.probs):
            for key, expected in (
                ("Score", n + p),
                ("P", p),
                ("Gate", p > 0.5),
                ("A", n),
                ("B", -n),
                ("Left", n + 2),
                ("Right", n + 3),
            ):
                np.testing.assert_array_equal(out["intervention" + key][case], expected)
        self.assertEqual(out["interventionGate"].dtype, np.int64)
        np.testing.assert_array_equal(out["depth"], [4, 2, 3])
        np.testing.assert_array_equal(out["mJ"], [39, 55])
        self.assertEqual(out["peakExtra"], 707)
