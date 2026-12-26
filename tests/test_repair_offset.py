"""Outcome-trained RTM write and empirical selection checks."""

import unittest

import numpy as np
import torch
from rtm_repair_offset_run import bounded, signed, training
from rtm_repair_offset_score import gates


class TestOffset(unittest.TestCase):
    def test_unit_cap_and_gradients(self):
        x = torch.tensor([[0.0, 0.0], [0.2, 0.3], [3.0, 4.0]], requires_grad=True)
        y = bounded(x)
        torch.testing.assert_close(
            y, torch.tensor([[0.0, 0.0], [0.2, 0.3], [0.6, 0.8]])
        )
        y.sum().backward()
        self.assertTrue(x.grad.isfinite().all())

    def test_separate_channels(self):
        f = torch.arange(12).reshape(1, 2, 6)
        link = torch.tensor([[[1, 1], [1, -1], [-1, 1], [-1, -1]]])
        p = torch.tensor([0.0, 0.5, 1.0])
        x = signed(f, link, p)
        self.assertEqual(x.shape, (1, 4, 3, 12))
        torch.testing.assert_close(x[0, 0, 1], 0.5 * f.ravel())
        self.assertFalse(x[0, 0, 0, :6].any())
        self.assertFalse(x[0, 0, 2, 6:].any())
        torch.testing.assert_close(x, -x.flip(1))

    def test_next_winner_hidden_from_inputs(self):
        rng = np.random.default_rng(13)
        a = {
            "observed": rng.integers(2, size=(4096, 7)),
            "cases": np.array([[0, 0], [0, 1], [1, 0], [1, 1]]),
            "train": rng.integers(2, size=96),
        }
        rows = training(a, 52)
        a["observed"][:, -1] ^= 1
        new = training(a, 52)
        np.testing.assert_array_equal(new[:, :3], rows[:, :3])
        np.testing.assert_array_equal(
            new[:, 3] != rows[:, 3], np.isin(rows[:, 1], [1, 2])
        )

    def test_thresholds_and_single_channels(self):
        hits = np.array([[[30, 28, 27, 29, 28, 29]]])
        both = hits - 24
        avg = np.array([[[0.74, 0.73, 0.72, 0.74, 0.70, 0.73]]])
        local = np.tile(avg[..., None], (1, 1, 1, 6))
        self.assertTrue(gates(hits, both, avg, local)[2].all())
        local[0, 0, 5, 2] = 0.77
        self.assertTrue(gates(hits, both, avg, local)[1].all())
        self.assertFalse(gates(hits, both, avg, local)[2].any())
        avg[0, 0, 3] = 0.75
        self.assertFalse(gates(hits, both, avg, local)[1].any())
