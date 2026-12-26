"""Conservative cost tests on equivalent branches and strict improvements."""

import unittest

import torch
from rtm_trust_receipt_conservative import conservative


class CostTests(unittest.TestCase):
    def test_harm(self):
        x = torch.tensor(
            [[0.1, 0.3, 0.2], [0.2, 0.15, 0.15], [0.35, 0.15, 0.35]],
            dtype=torch.float64,
        )
        old = x.clone()
        y = conservative(x)
        torch.testing.assert_close(
            y,
            torch.tensor(
                [[0.1, 0.4, 0.2], [0.25, 0.15, 0.15], [0.35, 0.15, 0.35]], dtype=x.dtype
            ),
        )
        self.assertTrue(torch.equal(old, x))
        self.assertTrue(torch.equal(conservative(x[:, [1, 0, 2]]), y[:, [1, 0, 2]]))

    def test_bad_shape(self):
        for x in (
            torch.zeros((9, 2)),
            torch.full((2, 3), float("nan")),
            torch.full((2, 3), 1.1),
        ):
            with self.assertRaises(AssertionError):
                conservative(x)
