import unittest

import numpy as np
import rtm_repair_fresh_detail as detail
import torch

path = detail.path
kernel = path.kernel
policy = kernel.policy
data = kernel.data


class Fresh(unittest.TestCase):
    def test_signal(self):
        v = torch.tensor([[[1.0, 0.7], [-1.0, -0.5]]])
        m = policy.run.FreshWrite(torch.eye(2))
        y = m.signal(v, torch.arange(9))
        torch.testing.assert_close(y[0], -y[2])
        torch.testing.assert_close(y[2], torch.tensor([1.0, 0.6]))
        torch.testing.assert_close(y[4], v[0, 0])
        torch.testing.assert_close(y[3], v[0, 1])
        torch.testing.assert_close(y[5] + y[7], y[0])
        torch.testing.assert_close(y[6] + y[8], y[2])
        torch.testing.assert_close(y[1], torch.zeros(2))
        with self.assertRaises(ValueError):
            m.signal(v, torch.tensor(-1))

    def test_schedule(self):
        a = data.designs()
        self.assertEqual(a["world"].shape, (32, 64, 3))
        np.testing.assert_equal(a["inspect"].sum(1), 16)
        for env, d, p in zip(a["params"], a["world"], a["inspect"], strict=True):
            j, b, _ = env
            self.assertEqual((d != b).sum(), 32 * int(j >= 0))
            if j >= 0:
                self.assertTrue((d[16:48, j] == 1 - b).all())
            self.assertTrue((p.sum(1) <= 1).all())

    def test_choices(self):
        y = np.arange(9, dtype=float)[None, None, :, None] - 1.5
        a, b = policy.choices(y, np.ones((1, 1, 2, 1)), np.array([0.75]))
        np.testing.assert_array_equal(a[0, 0, 0, :, 0], [False, False, True])
        np.testing.assert_array_equal(a[0, 0, 4, :, 0], [False] * 3)
        np.testing.assert_array_equal(a[0, 0, 7, :, 0], [False, True, True])
        np.testing.assert_allclose(b, 0.9)

    def test_rewards(self):
        probe, success, _ = kernel.actions.calls()
        fail, mass = kernel.condition(
            0,
            {"probe": probe, "success": success},
            np.array([[[0.27, 0.03], [0.63, 0.07]]]),
        )
        np.testing.assert_allclose(fail, [[0.7, 0.3, 0.1]])
        np.testing.assert_allclose(mass[:, 0], [1.0, 0.34, 0.66])

    def test_contamination(self):
        cost = np.zeros((32, 64, 3, 2, 2, 11))
        cost[8:16, 16:48, 0] = 0.7
        cost[8:16, 16:48, 1] = 0.2
        _, windows, other = detail.summary(cost)
        np.testing.assert_allclose(other, 0.2)
        np.testing.assert_allclose(windows[1], 0.7 / 3)
        np.testing.assert_allclose(windows[2], 0)

    def test_gate(self):
        avg = np.zeros((2, 3, 2, 2, 2, 11))
        avg[..., 4] = 0.1
        window = np.zeros((2, 3, 4, 2, 2, 11))
        window[:, 1:, 1] = 0.031
        window[1, 2, 1, 0, 0] = 0.029
        isolation = np.zeros((2, 3, 2, 2, 11))
        y = detail.judge(avg, window, isolation)
        self.assertEqual(y["passed"].sum(), 7)
        self.assertFalse(y["distinct"].any())
