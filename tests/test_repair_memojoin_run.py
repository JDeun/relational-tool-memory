import unittest

import numpy as np
import rtm_repair_memojoin_run as r
import torch
from test_repair_memocenter_layer import Curve, example


class TestTrace(unittest.TestCase):
    def test_features(self):
        phi = np.random.default_rng(7).normal(size=(32, 2, 2, 2, 6))
        x, sgn = r.inputs(phi, r.src.ROWS, (0, 0))
        y, _ = r.inputs(phi, r.src.ROWS, (0, 1))
        np.testing.assert_array_equal(x[:, 0], y[:, 0])
        np.testing.assert_array_equal(x[0], x[1])
        np.testing.assert_array_equal(x[0, 1], -x[2, 1])
        np.testing.assert_array_equal(x[0, 0], -x[4, 0])
        np.testing.assert_array_equal(sgn, np.tile([1, -1], 256))

    @torch.no_grad()
    def test_restored(self):
        phi = np.random.default_rng(8).normal(size=(32, 2, 2, 2, 10))
        rec, _, _ = example(16)
        net = r.layer.Join(8, 10, 5)
        z = r.answers(
            Curve(),
            rec,
            [net] * 3,
            phi,
            r.src.ROWS[:16],
            "cpu",
            np.array([1, 2, 3, 4]),
            np.arange(4),
        )
        self.assertEqual(z["liveStep"].shape, (3, 4, 8))
        self.assertEqual(z["logits"].shape, (4, 7, 16, 2))
        self.assertFalse(z["restoreError"].any())
        np.testing.assert_array_equal(z["logits"][0, 1], z["logits"][1, 1])
        np.testing.assert_array_equal(z["logits"][0, 2], z["logits"][2, 2])
        np.testing.assert_allclose(
            z["liveStep"][0], z["liveStep"][1] + z["liveStep"][2]
        )
