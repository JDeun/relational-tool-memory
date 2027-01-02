import unittest

import numpy as np
import rtm_repair_scale_run as run
import rtm_repair_scale_verify as v
import torch


class TestStrength(unittest.TestCase):
    def test_grid(self):
        idx = v.plan.index(np.linspace(0, 1, 129))
        np.testing.assert_array_equal(idx[:, [0, 64, 128]], [[0, 16, 32]] * 2)
        np.testing.assert_array_equal(idx[1, [2, 6, 10, 14]], [0, 2, 2, 4])
        self.assertTrue((idx[0, 64:] <= idx[1, 64:]).all())
        self.assertLess(idx[0, 112], idx[1, 112])

    def test_strength(self):
        m = run.Strength(torch.eye(2), torch.linspace(0, 1, 33))
        e = torch.eye(2)
        y = m.signal(e, torch.tensor([0, 16, 32]))
        torch.testing.assert_close(
            y, torch.tensor([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
        )
        with self.assertRaises(ValueError):
            m.signal(e, torch.tensor(33))

    def test_path(self):
        rng = np.random.default_rng(2207)
        g = np.linspace(0, 1, 5)
        k = rng.random((2, 2, 2, 3, 5, 5))
        k /= k.sum(-1, keepdims=True)
        r = rng.random((2, 2, 2, 3, 5, 2))
        world = np.array([[0, 0, 1, 1], [1, 1, 1, 0], [0, 1, 0, 1]])
        y, last = v.active.roll(k, r, world, g)
        ref, _, end = v.active.online.paths(k, r, g, world)
        np.testing.assert_allclose(y, ref)
        np.testing.assert_allclose(last, end)

    def test_adoption(self):
        avg = np.zeros((3, 2, 3, 2, 2, 10, 4))
        avg[..., 2] = 0.12
        avg[:, :, 1:, :, :, -1, 2] = 0.16
        avg[:, :, 2, :, :, 8, 2] = 0.126
        win = np.zeros((3, 2, 3, 4, 2, 2, 10, 4))
        win[1, 1, 2, 1, 1, 1, 0, 2] = 0.131
        avg[2, 1, 2, 1, 1, 8, 2] = 0.124
        out = v.detail.score(avg, win)
        self.assertEqual(out["passed"][1:].sum(), 14)
        self.assertEqual(out["passed"][1:].all(0).sum(), 7)
        self.assertFalse(out["distinct"].any())
