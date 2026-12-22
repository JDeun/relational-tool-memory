import unittest

import numpy as np
import rtm_repair_memofactor_data as d
import rtm_repair_memofactor_layer as p
import torch
from test_repair_memocenter_layer import Curve, example


class TestFactor(unittest.TestCase):
    def test_cancellation(self):
        rec, _, _ = example(8)
        pair = torch.randn(8, 2, 8)
        for mode in p.MODES:
            for i in range(2):
                a = pair.clone()
                a[:, i] = 0
                torch.testing.assert_close(
                    p.contrast(Curve(), rec, mode, a),
                    torch.zeros(8, 2),
                    atol=1e-5,
                    rtol=0,
                )

    def test_weights(self):
        state = {}
        for mode in p.MODES:
            net = p.Joint(8, 10, (3, 6))
            for k, x in net.state_dict().items():
                state[mode + "_" + k.replace(".", "_")] = x.numpy()
        saved = p.restore(state, 8, 10, (3, 6), "cpu")
        for name, m in zip(p.MODES, saved, strict=True):
            np.testing.assert_array_equal(
                m.direction.numpy(), state[name + "_direction"]
            )
        del state["bilinear_direction"]
        with self.assertRaises(KeyError):
            p.restore(state, 8, 10, (3, 6), "cpu")

    def test_fits(self):
        rec, _, _ = example(4096)
        args = (
            Curve(),
            rec,
            torch.randn(4096, 2, 10) * 0.02,
            torch.ones(4096),
            torch.arange(4096) % 2,
            torch.rand(4096, 2).round(),
        )
        batches = torch.tensor(d.layouts()["trainBatches"])
        fits = [p.fit(*args, name, (3, 6), batches) for name in p.MODES]
        for i, (net, c) in enumerate(fits):
            self.assertEqual(c.shape, (80, 4))
            self.assertEqual(c[:, 3].sum().item() > 0, i < 3)
            torch.testing.assert_close(c[:, 1:].sum(1), c[:, 0])
            self.assertFalse(any(v.requires_grad for v in net.parameters()))
