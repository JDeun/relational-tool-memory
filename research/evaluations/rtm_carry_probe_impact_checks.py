"""Cross-check training-only example weighting and the paired training objective."""

import unittest

import rtm_carry_probe_impact as run
import torch


class Impact(unittest.TestCase):
    def test_cap_and_independent_normalization(self):
        b = torch.tensor(
            [[[0.5, 0.5], [0, 0], [0, 0]], [[0.5, 0], [0, 0.5], [0, 0]]],
            dtype=torch.float64,
        )
        b = torch.stack((b, b[[0, 0]]))
        expected = b.new_tensor([[0.4, 1.6], [1, 1]])
        torch.testing.assert_close(run.weights(b), expected)
        torch.testing.assert_close(run.weights(b.flip(-1)), expected)
        torch.testing.assert_close(run.weights(b.roll(1, -2)), expected)

    def test_schedule_and_weighted_brier(self):
        class Toy:
            def score(self, z, kind):
                return (z[..., 0] * z[..., 1])[:, :4]

        x = torch.ones(2, 3, 2, 8, dtype=torch.float64)
        b = torch.zeros(2, 3, 3, 2, dtype=x.dtype)
        b[:, :, 0, 1] = x.new_tensor([[0.3, 0.5, 0.2], [0.6, 0.3, 0.2]])
        b[:, :, 0, 0] = 1 - b[:, :, 0, 1]
        y = x.new_tensor([1, 0, 1])
        w = x.new_tensor([[0.5, 1, 1.5], [1, 0.5, 1.5]])
        schedule = torch.tensor([[1, 0, 1]])
        inputs = (x, b, y)
        _, loss = run.study.fit(Toy(), "direct", inputs, schedule, w)
        expected = (
            0.9 * (0.25 + 0.49 * 0.5 + 0.25) + 0.1 * (0.09 * 0.5 + 0.16 + 0.09 * 0.5)
        ) / 3
        self.assertAlmostEqual(loss[0], expected)
        old = run.study.fit(Toy(), "direct", inputs, schedule)
        new = run.study.fit(Toy(), "direct", inputs, schedule, torch.ones_like(w))
        self.assertEqual(old[1], new[1])
        self.assertTrue(torch.equal(old[0], new[0]))
