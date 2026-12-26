"""Paired training order, identical prefixes and four-state memory controls."""

import unittest

import numpy as np
import rtm_record_pair_contrast as contrast
import rtm_record_recovered_direct as task
import torch


class RecoveryChecks(unittest.TestCase):
    def test_training_pairs(self):
        raw = contrast.schedule(False)
        other = contrast.schedule(True)
        np.testing.assert_array_equal(raw[:, ::2], other[:, ::2])
        for order in (raw, other):
            for epoch in order.reshape(2, -1):
                np.testing.assert_array_equal(np.sort(epoch), np.arange(8192))
            a, c = order[:, ::2], order[:, 1::2]
            np.testing.assert_array_equal(a % 64, c % 64)
            np.testing.assert_array_equal(a // 4096, c // 4096)
            np.testing.assert_array_equal((a // 512) % 4, (c // 512) % 4)
        np.testing.assert_array_equal(
            raw[:, 1::2] - raw[:, ::2], np.full((512, 16), 2048)
        )
        self.assertTrue((raw[:, 1::2] != other[:, 1::2]).all())

    def test_error_components(self):
        y = torch.tensor([0.0, 1.0])
        p = torch.tensor(0.3, requires_grad=True)
        loss = contrast.objective(p - y, True)
        self.assertAlmostEqual(float(loss.detach()), 0.04 + 2 * 0.25, places=6)
        loss.backward()
        self.assertAlmostEqual(float(p.grad), -0.4, places=6)

    def test_gap_is_zero_when_identical(self):
        y = np.array([[0.0, 1.0], [1.0, 0.0]])
        a = np.full_like(y, 0.2)
        r = contrast.gap.contrast(a, 1 - a, y, {"all": np.ones(2, bool)})["all"]
        self.assertAlmostEqual(r["gap"], 0.0)
        self.assertAlmostEqual(r["gain"], 0.0)

    def test_same_endpoints(self):
        rng = np.random.default_rng(101001)
        data = rng.dirichlet(np.ones(8), size=(32, 2)).reshape(32, 2, 4, 2)
        old = task.data.collapse(data)
        x = data.reshape(32, 16) / 2
        _, _, ref = task.fit.basic.inputs(old.tolist(), "cpu")
        for name in ("merged", "equal", "linear", "recovered", "reverse"):
            _, _, z = task.fit.inputs(x.tolist(), "cpu", name)
            torch.testing.assert_close(z, ref, atol=1e-7, rtol=0)
