"""Temporal inputs and cause supervision invariants."""

import unittest

import rtm_retention_temporal as temporal
import torch


class TemporalTests(unittest.TestCase):
    def test_lags_and_prefix(self):
        p = torch.arange(60, dtype=torch.float64).reshape(2, 10, 3)
        x = temporal.features(p, True)
        self.assertEqual(x.shape, (2, 10, 9))
        for j in range(1, 11):
            self.assertTrue(torch.equal(x[:, :j], temporal.features(p[:, :j], True)))
        self.assertTrue(torch.equal(x[:, 8, 7:], p[:, 0, 1:]))
        self.assertTrue((x[:, 0, 3:] == 0).all())
        tiled = temporal.features(p, False)
        self.assertTrue(torch.equal(tiled[..., 1:3], tiled[..., 7:]))

    def test_support(self):
        p = torch.tensor(
            [[[0.25, 0.25], [0.25, 0.25], [0.0, 0.0]]] * 12, dtype=torch.float64
        )
        pred = temporal.predict(p, torch.zeros(9, 2, dtype=p.dtype), True)
        self.assertTrue(torch.equal(pred[:, :3], p.sum(-1)))
        self.assertTrue((pred[:, 3] == 0.5).all())
        self.assertTrue(
            (
                temporal.predict(p, torch.ones(9, 2, dtype=p.dtype), True)[:, 2] == 0
            ).all()
        )
