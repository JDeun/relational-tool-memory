"""Test both cache types, the paired difference and exact weighted mean."""

import unittest

import numpy as np
import rtm_repair_centered_run as run
import test_repair_relay_reader as fixtures
import torch


class CenteredTests(unittest.TestCase):
    def test_arms(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(13)
            for shared in (False, True):
                r = fixtures.TestRelay().make(shared, shared)
                slot = run.Centered(
                    r.net, "gemma" if shared else "qwen", r.tokens, r.mask, [4, 1]
                )
                h = torch.randn(1, 64, 2, 2, dtype=torch.float64) * 0.08
                h[:, 3] = 0
                order = torch.tensor([0, 1])
                f = torch.tensor([0.7, 0.7], dtype=torch.float64)
                a, t = run.measure(slot, f, order, h.expand(2, -1, -1, -1), True)
                self.assertLess(a["live"].max(), 1e-5)
                self.assertEqual(t.shape, (9,))
                self.assertEqual(a["logits"].shape, (2, 7, 2, 2, 2, 16, 2))
                np.testing.assert_array_equal(a["logits"][:, 0], a["logits"][:, 6])
                run.finish(a, h.numpy().reshape(1, 2, 2, 16, 2, 2), np.array([0.7]))
                self.assertEqual(a["margin"].shape, (15, 1, 2, 2, 16))
                np.testing.assert_array_equal(a["margin"][10], a["margin"][0])
                self.assertEqual(a["margin"][0, 0, 0, 0, 3], a["margin"][5, 0, 0, 0, 3])

    def test_mean(self):
        z = torch.linspace(-1, 1, 11, dtype=torch.float64)
        a = torch.linspace(1, -1, 8, dtype=z.dtype).expand(11, 8)
        d = torch.sin(a)
        b = run.calibrate(a, d, z)
        torch.testing.assert_close((b * d.abs()).sum(1) / d.abs().sum(1), z)
        self.assertLessEqual(b.abs().max().item(), 1.0)
        with self.assertRaises(ValueError):
            run.calibrate(a, d * 0, z)

    def test_cancellation(self):
        h = np.ones((1, 2, 2, 16, 2, 2)) * 0.12
        data = {
            "logits": np.zeros((2, 7, 2, 2, 2, 16, 2)),
            "off": np.zeros((2, 2)),
            "empty": np.ones((2, 2)),
            "beta": np.zeros((2, 8)),
            "derivative": np.ones((2, 8)),
        }
        data["logits"][0, ..., 0] = 7
        run.finish(data, h, np.array([0.7]))
        self.assertEqual(data["margin"][0].max(), 0.0)
        self.assertEqual(data["margin"][1].min(), 3.5)
