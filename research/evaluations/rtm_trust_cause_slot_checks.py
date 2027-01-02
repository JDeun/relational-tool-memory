"""R1783-85. Check availability, controlled writes, mixed derivatives and path loss."""

import unittest

import numpy as np
import rtm_trust_cause_slot_score as score
import torch

net = score.trial.net


class SlotChecks(unittest.TestCase):
    def test_no_future_and_delayed_correction(self):
        flags = np.array([[1, 0, 1, 1, 0, 1]], bool)
        z = np.zeros((3, 1, 6, 4, 2))
        z[0, 0, :, 0, 1] = np.arange(1, 7)
        pos, x = score.data.collect(flags, z)
        np.testing.assert_array_equal(pos[0, 5], [3, 2, 0, -1, -1, -1, -1])
        self.assertFalse(x[0, :2].any())
        z[0, 0, 2, 0, 1] = 15.0
        _, y = score.data.collect(flags, z)
        np.testing.assert_array_equal(x[0, :3], y[0, :3])
        self.assertEqual(y[0, 3, 0, 0, 1], 15)
        self.assertEqual(y[0, 5, 1, 0, 1], 15)
        self.assertEqual(y[0, 5, 2, 0, 1], 1)

    def test_slot_limit(self):
        z = np.zeros((3, 1, 9, 4, 2))
        with self.assertRaises(AssertionError):
            score.data.collect(np.ones((1, 9), bool), z)

    def test_reverse_only_filled_slots(self):
        x = torch.zeros((8, 73))
        w = torch.eye(8).repeat(2, 1, 1)
        for i in range(8):
            for j in range(i):
                x[i, 8 + 8 * j] = j + 1
            x[i, 64] = 42
            x[i, -1] = i
        rev = net.writes(x, w, "reverse")
        for i in range(8):
            self.assertEqual(
                rev[i, 0].tolist(), list(range(i, 0, -1)) + [0] * (7 - i) + [42]
            )
        latest = net.writes(x, w, "latest")
        self.assertFalse(latest[:, :, 1:7].any())
        self.assertTrue((latest[:, 0, 7] == 42).all())

    def test_corners_and_erasure(self):
        generator = torch.Generator().manual_seed(1784)
        x = torch.randn(5, 73, generator=generator)
        w = torch.randn(2, 8, 8, generator=generator)
        z = net.writes(x, w, "internal")
        full, past, relation, off = net.corners(z).chunk(4)
        torch.testing.assert_close(z, full)
        torch.testing.assert_close(past, net.writes(x, w, "no_relation"))
        torch.testing.assert_close(relation, net.writes(x, w, "no_episode"))
        torch.testing.assert_close(z, relation + past)
        for item in (past, relation, off):
            self.assertFalse(net.Reader.score(None, item, "direct").any())

    def test_mixed_derivative_axes(self):
        rng = torch.Generator().manual_seed(1785)
        h = torch.randn(4, 8, 56, dtype=torch.float64, generator=rng)
        h = h - h.mean(0)

        def fn(z):
            return net.contract(z, h) + z[:, 0, :4] ** 2

        estimate, scale = net.mixed_hessian(fn)
        torch.testing.assert_close(estimate, h)
        self.assertGreater(scale, 0)

    def test_path_expectation(self):
        rng = np.random.default_rng(1785)
        p = rng.random((2, 2, 3, 5))
        y = rng.integers(2, size=(3, 5)).astype(float)
        a = rng.random((3, 5, 256))
        values = score.extra_costs(p, y, a)
        for i, v in enumerate(values):
            weights = score.fit.early.MASS
            z = p[i, 0, ..., None] * (1 - a) + p[i, 1, ..., None] * a
            np.testing.assert_allclose(
                v, ((z - y[..., None]) ** 2) @ weights, rtol=0, atol=1e-12
            )
