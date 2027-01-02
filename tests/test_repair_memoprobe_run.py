import unittest

import numpy as np
import rtm_repair_memoprobe_run as r
import torch
from test_repair_memocenter_layer import Curve, example


class TestGrid(unittest.TestCase):
    @torch.no_grad()
    def test_grid(self):
        rec, net, _ = example(8)
        gate = r.layer.prior.Select()
        rows = r.src.ROWS[::128].copy()
        rows[:, 0] = np.arange(8) * 4
        rng = np.random.default_rng(841)
        phi = rng.normal(size=(32, 3, 2, 16)) * 0.05
        phi[1, 0, 0] = phi[0, 0, 0]
        d = {"testPhi": phi, "liveRows": np.arange(8), "liveWorld": np.arange(8) % 2}
        raw = r.answers(Curve(), rec, [net] * 4, [gate] * 4, d, "cpu", rows)
        self.assertEqual(raw["logits"].shape, (8, 8, 5, 5, 8, 2))
        self.assertFalse(raw["restoreError"].any())
        np.testing.assert_array_equal(
            raw["logits"][0, :, :, :, 0], raw["logits"][2, :, :, :, 0]
        )
        self.assertEqual(raw["liveStep"].shape, (5, 8, 8))
        self.assertTrue(np.isfinite(raw["alpha"]).all())

    def test_slots(self):
        d = {"liveRows": np.arange(32) * 32, "liveWorld": np.arange(32) // 8 % 2}
        np.testing.assert_array_equal(np.sort(r.slots(d)), np.arange(8).repeat(4))
