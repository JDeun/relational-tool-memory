"""Training target and gradient checks independent of Qwen loading."""

import unittest

import rtm_carry_delivery_advantage_policy as model
import torch


class AdvantageTests(unittest.TestCase):
    def test_wait_after_stop(self):
        # A fresh decision at check two still has a well-defined advantage if check one stopped.
        gain = torch.tensor(
            [
                [
                    [3.0, 2.0, -2.0, 0.0, 1.0, 3.0, -1.0, 1.0],
                    [1.0, -2.0, 1.0, 2.0, 2.0, 0.0, 1.0, 3.0],
                    [2.0, 1.0, 2.0, 1.0, 3.0, 2.0, 1.0, 2.0],
                ]
            ],
            dtype=torch.float64,
        )
        q = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.float64) / 36
        hit = torch.tensor([[[True, False] * 4, [False, True, False, True] * 2]])
        a, ref = model.labels.advantages(gain, q, hit)
        expected = torch.zeros_like(a)
        for word in range(8):
            future = gain[0, 1 if hit[0, 1, word] else 2, word]
            expected[0, word % 2] += q[0, word] * (gain[0, 0, word] - future)
            expected[0, 2 + word % 4] += q[0, word] * (
                gain[0, 1, word] - gain[0, 2, word]
            )
            self.assertEqual(
                ref[0, word], gain[0, 0, word] if word % 2 == 0 else future
            )
        torch.testing.assert_close(expected, a)

    def test_aggregate_before_sign(self):
        # Opposite futures at the same prefix cancel, even when both would be decisive.
        g = torch.tensor([[[4.0, 1.0, -4.0, 1.0], [0.0, 1.0, 0.0, 1.0]]])
        a, _ = model.labels.advantages(
            g, torch.full((1, 4), 0.25), torch.ones(1, 1, 4, dtype=torch.bool)
        )
        self.assertFalse(a.any())

    def test_sign_and_scale(self):
        logits = torch.zeros(3, requires_grad=True)
        advantage = torch.tensor([-3.0, 0.0, 2.0])
        model.objective(logits, advantage).backward()
        torch.testing.assert_close(logits.grad, -advantage)
