"""R894. Validate online schedules and separation between forecasts and training labels."""

import unittest

import numpy as np
import rtm_pair_horizon_score as score
import torch


class Horizon(unittest.TestCase):
    def test_exact_opportunity_cost(self):
        scores = np.zeros((128, 8))
        scores[0::8, 0] = 7 / 8
        scores[1::8, 0] = 7 / 8 + 1e-4
        scores[5::8, 4] = 0.8
        scores[3::8, 7] = 1
        times = score.plan(scores, 1.0)
        times = times.reshape(16, 8)
        self.assertTrue((times[:, 1] == 0).all())
        self.assertTrue((times[:, 5] == 4).all())
        self.assertEqual(int((times < 8).sum()), 32)

    def test_last_forced_inspections(self):
        scores = -np.ones((128, 8))
        times = score.plan(scores, 0)
        self.assertEqual(int((times == 7).sum()), 32)
        self.assertEqual(int((times < 7).sum()), 0)
        self.assertTrue((times.reshape(16, 8)[:, :2] == 7).all())

    def test_signed_benefit_and_no_future_data(self):
        rng = np.random.default_rng(89401)
        x = rng.dirichlet(np.ones(8), size=(128, 8, 2)).reshape(128, 8, 16) / 2
        truth = rng.random(128) < 0.5
        y = rng.integers(0, 2, (128, 8))
        _, off, on, p = score.trial.choice.decode(x)
        benefit = (p - y) ** 2 - (np.where(truth[:, None], on, off) - y) ** 2
        target = score.task.targets(x, truth, y) + score.task.value(x)
        self.assertTrue(np.any(target < 0) and np.any(target > 0))
        for j in range(8):
            np.testing.assert_allclose(
                target[:, j], benefit[:, j:].mean(1), atol=1e-12, rtol=0
            )
            changed = x.copy()
            changed[:, j:] = x[::-1, j:]
            first = score.schedule(score.task.value(x), 0.01)
            second = score.schedule(score.task.value(changed), 0.01)
            np.testing.assert_array_equal(first.clip(max=j), second.clip(max=j))

    def test_control_removal(self):
        rng = np.random.default_rng(89402)
        x = rng.dirichlet(np.ones(8), size=(128, 8, 2)).reshape(128, 8, 16) / 2
        m, d = score.train.tensors([{"x": x.tolist()}], "cpu")
        w = torch.tensor(rng.normal(size=(8, 8)), dtype=torch.float32)
        for fn in (score.linear, score.bilinear):
            self.assertTrue(fn(m, d, w).abs().max() > 0)
            self.assertFalse(fn(m, d, torch.zeros_like(w)).any())
            self.assertFalse(fn(m, torch.zeros_like(d), w).any())
