"""Check the distinction between episode status and the value of an old record."""

import unittest

import numpy as np
import rtm_record_episode as episode
import torch


class EpisodeChecks(unittest.TestCase):
    def setUp(self):
        self.x = torch.zeros((4, 2, 4, 2), dtype=torch.float64)
        self.x[..., 0] = torch.eye(4, dtype=torch.float64)[:, None, :]
        self.h = torch.linspace(0.2, 0.8, 4, dtype=torch.float64)

    def test_absent_cause_and_probability_ratio(self):
        z, fraction = episode.features(self.x, self.h, "conditional")
        self.assertTrue(torch.isfinite(z).all())
        np.testing.assert_array_equal(fraction.numpy(), [0, 1, 0, 0])
        np.testing.assert_allclose(z[:, 1].sigmoid().numpy(), [0, 1, 1, 1], atol=1.1e-6)
        np.testing.assert_allclose(z[:, 2].sigmoid().numpy(), [0, 0, 0, 1], atol=1.1e-6)

    def test_control_inputs(self):
        one, _ = episode.features(self.x, self.h, "no_clock")
        two, _ = episode.features(self.x, 1 - self.h, "no_clock")
        torch.testing.assert_close(one, two)
        a, _ = episode.features(self.x, self.h, "clock")
        b, _ = episode.features(self.x.flip(0), self.h, "clock")
        torch.testing.assert_close(a, b)

    def test_original_distribution_without_calibration(self):
        mass = torch.tensor([[0.15, 0.35, 0.25, 0.25]], dtype=torch.float64)
        x = mass[:, None, :, None].expand(1, 2, 4, 2) / 2
        z, fraction = episode.features(x, self.h[:1], "conditional")
        e, d = z[:, 1:3].sigmoid().unbind(-1)
        torch.testing.assert_close(e * d, mass[:, 3])
        torch.testing.assert_close(e * (1 - d) * fraction, mass[:, 1])
