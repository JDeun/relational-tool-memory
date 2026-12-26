"""Center exactly once, on both write inputs but never on the direct stopping rule."""

import unittest

import rtm_carry_delivery_center_policy as model
import torch


class CenterTests(unittest.TestCase):
    def test_mass(self):
        # Give all mass to one received path with one observation per level.
        x = torch.randn(
            (3, 254, 2, 8),
            generator=torch.Generator().manual_seed(195601),
            dtype=torch.float64,
        )
        q = torch.zeros((3, 256), dtype=torch.float64)
        q[0, 0] = q[1, 255] = q[2, 85] = 1
        expected = torch.stack(
            [x[i, model.policy.INDEX[:, word]] for i, word in enumerate((0, 255, 85))]
        ).mean((0, 1))
        torch.testing.assert_close(model.training.center(x, q), expected)

    def test_write(self):
        policy = model.policy
        mean = torch.arange(16, dtype=torch.float64).reshape(2, 8) / 16
        x = mean.unsqueeze(0).repeat(5, 1, 1)
        weight = torch.eye(8, dtype=torch.float64).repeat(2, 1, 1)
        original = policy.study.write(x, weight)
        before = policy.logits(x, torch.zeros(5, dtype=x.dtype))
        w = torch.ones(127, dtype=x.dtype)
        raw = policy.read(None, x - mean, "mlp", w)
        with model.centered(mean):
            self.assertFalse(policy.study.write(x, weight).any())
            torch.testing.assert_close(policy.read(None, x, "mlp", w), raw)
            torch.testing.assert_close(
                policy.logits(x, torch.zeros(5, dtype=x.dtype)), before
            )
        torch.testing.assert_close(policy.study.write(x, weight), original)
