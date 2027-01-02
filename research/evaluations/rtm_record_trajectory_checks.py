"""Check that the new history feature only reads earlier observations."""

import unittest

import numpy as np
import rtm_record_trajectory as task
import torch


class HistoryChecks(unittest.TestCase):
    def test_peak_excludes_current_and_future(self):
        x = torch.tensor([[0.2, 0.5, 0.1, 0.9], [0.0, 0.0, 0.0, 1.0]])
        expected = torch.tensor([[0.0, 0.2, 0.5, 0.5], [0.0, 0.0, 0.0, 0.0]])
        torch.testing.assert_close(task.history(x, "peak"), expected)
        for i in range(x.size(1)):
            changed = x.clone()
            changed[..., i:] = 1
            torch.testing.assert_close(
                task.history(changed, "peak")[..., : i + 1], expected[..., : i + 1]
            )

    def test_off_and_lag(self):
        x = torch.tensor([[0.1, 0.5, 0.2]])
        torch.testing.assert_close(
            task.history(x, "lag"), torch.tensor([[0.0, 0.1, 0.5]])
        )
        torch.testing.assert_close(task.history(x, "off").logit(), torch.zeros_like(x))

    def test_rotated_training(self):
        x = torch.arange(128, dtype=torch.float64)[:, None].expand(-1, 64) / 128
        y = task.history(x, "rotated")
        self.assertTrue((y[:, 0] == 0).all())
        torch.testing.assert_close(y[::8, 1], x[7::8, 0])
        torch.testing.assert_close(y[1::8, 1], x[::8, 0])

    def test_stratified_bootstrap(self):
        x = np.zeros((4, 2, 8, 64))
        x[:, 1] = 1
        self.assertEqual(task.prior.interval(x), [0.5, 0.5])
