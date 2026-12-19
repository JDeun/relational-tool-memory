import unittest

import numpy as np
import rtm_carry_online_budget_observation_order as a
import torch

from research.runtime.rtm_observation_order import (
    ObservationOrder,
    accumulate,
    inputs,
    observed,
)


class ObservationTest(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(5310)
        self.x = torch.from_numpy(r.random((90, 43)))
        self.x[:, 1:4] = torch.eye(3, dtype=torch.float64).repeat(30, 1)
        self.x[:, 5] = (self.x[:, 5] > 0.5).double()
        self.f = torch.from_numpy(r.random(90))
        self.obs = observed(self.x, self.f)
        self.z = torch.from_numpy(r.random((3, 90)))
        self.y = torch.from_numpy(r.integers(0, 2, 90)).double()
        self.w = torch.from_numpy(r.random((3, 90)))
        self.stats = accumulate(self.obs, self.z, self.y, self.w)

    def test_equivalence(self):
        change, context = inputs(self.obs, self.z)
        x = (change[..., None] * context[None, :, None, :]).reshape(-1, 36).numpy()
        w = self.w.numpy().ravel()
        y = np.tile((self.y - self.f).numpy(), 3)
        gram = (x.T * w) @ x
        b = np.linalg.solve(gram + 0.1 * np.diag(np.diag(gram)), (x.T * w) @ y)
        model = ObservationOrder(self.stats)
        np.testing.assert_allclose(
            model.coefficient.flatten().numpy(), b, rtol=1e-11, atol=1e-11
        )
        expected = np.clip(self.f.numpy() + (x @ b).reshape(3, 90), 0, 1)
        np.testing.assert_allclose(
            model(self.obs, self.z).numpy(), expected, rtol=0, atol=1e-12
        )

    def test_unchanged_and_no_order(self):
        model = ObservationOrder(torch.zeros_like(self.stats))
        torch.testing.assert_close(model(self.obs, self.z), self.f.expand_as(self.z))
        limited = ObservationOrder(self.stats, False)
        self.assertFalse(limited.coefficient[4:].any())
        z = limited(self.obs, self.z)
        torch.testing.assert_close(z, z[0].expand_as(z))
        model = ObservationOrder(self.stats)
        self.x[:, 11:] = 0
        torch.testing.assert_close(
            model(observed(self.x, self.f), self.z.roll(1, 0)),
            model(self.obs, self.z).roll(1, 0),
        )

    def test_strict_inputs(self):
        with self.assertRaises(ValueError):
            accumulate(self.obs, self.z, self.y, -self.w)
        with self.assertRaises(ValueError):
            inputs(self.obs, self.z + 1)
        with self.assertRaises(ValueError):
            ObservationOrder(self.stats[:5])
        self.x[0, 1:4] = 0
        with self.assertRaises(ValueError):
            observed(self.x, self.f)

    def test_matched_controls(self):
        obs = (None, None, None, self.x.numpy(), None, self.f.numpy())
        raw = np.random.default_rng(73).random((3, 10, 90))
        models = [ObservationOrder(self.stats)] * 4 + [
            ObservationOrder(self.stats, False)
        ]
        gates = [a.prior.OrderTrust(np.zeros((2, 24)))] * 4
        out = a.forecast(obs, raw, models, gates)
        np.testing.assert_array_equal(out[:, 1], out[:, 4])
        np.testing.assert_array_equal(out[:, 11:14], raw[:, 5:8])
        np.testing.assert_allclose(
            out[:, 8], np.broadcast_to(raw[:, 0].mean(0), (3, 90))
        )
        np.testing.assert_allclose(out[:, 7], np.broadcast_to(out[0, 7], (3, 90)))
        self.assertFalse(np.array_equal(out[:, 0], out[:, 4]))
