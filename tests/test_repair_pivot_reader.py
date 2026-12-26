"""Synthetic relay tests that exercise the actual batched pivot path."""

import unittest

import numpy as np
import rtm_repair_pivot_run as run
import test_repair_relay_reader as fixtures
import torch


class PivotTests(unittest.TestCase):
    def test_architectures(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(9)
            old = torch.get_num_threads()
            self.addCleanup(torch.set_num_threads, old)
            torch.set_num_threads(1)
            for shared in (False, True):
                sample = fixtures.TestRelay().make(shared, shared)
                slot = run.mod.Pivot(
                    sample.net,
                    "gemma" if shared else "qwen",
                    sample.tokens,
                    sample.mask,
                    [4, 1],
                )
                hist = torch.randn(2, 64, 2, 2) * 0.2
                order = torch.tensor([0, 1])
                focus = torch.tensor([0.0, -0.8])
                out, t = run.measure(slot, focus, order, hist, True)
                self.assertLess(out["live"].max(), 1e-5)
                self.assertLess(out["orthogonality"].max(), 1e-6)
                self.assertEqual(t.shape, (9,))
                np.testing.assert_array_equal(out["logits"][:, 0], out["logits"][:, 8])
                np.testing.assert_allclose(
                    out["logits"][0, 0], out["logits"][0, 4], atol=1e-6
                )
                self.assertLess(abs(out["alpha"][0]).max(), 1e-6)
                self.assertGreater(abs(out["alpha"][1]).max(), 0)
                np.testing.assert_allclose(out["valueRatio"], 0.05, atol=1e-6)

    def test_orientation(self):
        a = torch.tensor([[[0.2, 0.1], [0.1, 0.4]]])
        b = torch.tensor([[[0.2, 0.2], [0.2, 0.3]]])
        z = run.mod.gate(a, b)
        torch.testing.assert_close(run.mod.gate(b, a), -z)
        torch.testing.assert_close(run.mod.gate(a.flip(1), b.flip(1)), -z)
        torch.testing.assert_close(run.mod.gate(a, a), torch.zeros_like(z))

    def test_pure(self):
        h = np.zeros((1, 2, 2, 16, 2, 2))
        h[..., 0, 0] = 0.5
        h[..., 1, 0] = 0.5
        a = {
            "alpha": np.zeros((2, 4)),
            "derivative": np.ones((2, 4)),
            "empty": np.zeros((2, 2)),
        }
        out, _ = run.controls(a, h, np.array([0.7]))
        self.assertEqual(out.shape, (4, 1, 2, 2, 16))
        np.testing.assert_allclose(
            out[:, 0, 0, 0, 0], [0.5 * np.tanh(0.35), 0.5 * np.tanh(1.4), 0.5, 0]
        )

    def test_each_channel_survives(self):
        z = torch.tensor([[[[1.0, -0.4], [0.5, 0.3]]]])
        v = torch.ones(1, 1, 1)
        x = run.mod.values(v, z)
        torch.testing.assert_close(x.flatten(), torch.tensor([0.6, -0.8]))
        with self.assertRaises(ValueError):
            run.mod.values(v, z[..., 0])
