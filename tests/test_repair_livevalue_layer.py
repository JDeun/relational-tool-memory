"""Synthetic comparison of paired PyTorch routing and the NumPy policy replay."""

import unittest

import numpy as np
import torch
from rtm_repair_livevalue_layer import route
from rtm_repair_writevalue_check import rebuild


class LiveWriteValue(unittest.TestCase):
    def test_all_modes_and_original_display_signals(self):
        d = torch.tensor([0.4, -0.4, -0.25, 0.25, 0.5, -0.5])
        agree = torch.tensor([0.3, -0.3, 0.75, 0.5, 0.25, -0.75], dtype=torch.float64)
        confidence = torch.tensor([0, 0.5, 1.0])
        beta = torch.zeros((12, 2), dtype=torch.float64)
        beta[0] = torch.tensor([-0.25, 0.25])
        beta[6] = torch.tensor([2, 1])
        mode, late = route(d, agree, confidence, beta)
        self.assertEqual(mode.dtype, torch.int8)
        self.assertEqual(mode.tolist(), [0, 2, 1])
        torch.testing.assert_close(late, torch.tensor([0, 0, 0.3125, 0.625, 0.5, -0.5]))
        self.assertEqual(late.dtype, d.dtype)
        self.assertEqual(late.device, d.device)
        self.assertEqual(mode.device, d.device)

    def test_matches_numpy_and_swapped_displays(self):
        rng = np.random.default_rng(723601)
        for dtype in (torch.float16, torch.float32, torch.float64):
            d = torch.tensor(rng.uniform(-1, 1, 73), dtype=dtype)
            paired = torch.stack((d, -d), dim=1).flatten()
            z = torch.tensor(rng.uniform(-1, 1, (2, 146)), dtype=dtype)
            agree = z.T[:, 0]
            confidence = torch.tensor(rng.uniform(size=73), dtype=torch.float64)
            beta = torch.tensor(rng.normal(size=(12, 2)), dtype=torch.float64)
            mode, late = route(paired, agree, confidence, beta)
            a = (agree[::2].double() - agree[1::2].double()) / 2
            reference = rebuild(
                d.numpy(),
                a.numpy(),
                confidence.numpy(),
                np.tile(beta.numpy(), (3, 1, 1)),
            )
            np.testing.assert_array_equal(mode.numpy(), reference[0])
            swap = torch.arange(len(paired)) ^ 1
            flipped, other = route(paired[swap], agree[swap], confidence, beta)
            torch.testing.assert_close(flipped, mode)
            torch.testing.assert_close(other, late[swap])
            self.assertEqual(late.dtype, dtype)
            self.assertTrue((late.abs() <= 1).all())

    def test_near_ties_are_compared_to_the_best(self):
        d = torch.tensor([1, -1], dtype=torch.float32)
        beta = torch.zeros((12, 2), dtype=torch.float64)
        for first, second, winner in (
            (0, 0, 2),
            (0, -1e-12, 2),
            (-0.6e-12, -1.2e-12, 1),
            (-2e-12, -3e-12, 0),
            (1, 1 - 2e-12, 1),
        ):
            beta[0, 0], beta[0, 1] = first, second
            mode, _ = route(d, d, torch.ones(1), beta)
            self.assertEqual(mode.item(), winner)

    def test_invalid_inputs(self):
        d = torch.tensor([0.25, -0.25])
        valid = (d, d, torch.ones(1), torch.ones((12, 2)))
        for index, bad in (
            (0, d[:1]),
            (0, d.long()),
            (0, d.abs()),
            (0, 5 * d),
            (0, d * torch.nan),
            (1, d[:1]),
            (1, d * torch.inf),
            (1, -5 * d),
            (2, d),
            (2, torch.tensor([-0.1])),
            (2, torch.tensor([1.1])),
            (2, torch.tensor([torch.nan])),
            (3, torch.ones((2, 12))),
            (3, torch.full((12, 2), torch.inf)),
            (3, torch.empty((12, 2), device="meta")),
        ):
            args = list(valid)
            args[index] = bad
            with self.subTest(index=index), self.assertRaises(ValueError):
                route(*args)
