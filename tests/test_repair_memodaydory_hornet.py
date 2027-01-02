import unittest

import rtm_repair_memodaydory_hornet as h
import torch


class Controller(unittest.TestCase):
    def test_one(self):
        table = h.oracle(0.75, 0.5)
        self.assertEqual(
            table.tolist(), [[-0.75, 0], [0, -0.375], [0, 0.375], [0.75, 0]]
        )

    def test_timing(self):
        a = h.sample(359210, 8, 5)
        self.assertEqual(a.inputs.probe.shape, (8, 4))
        self.assertEqual(a.inputs.report.shape, (8, 5))

    def test_access(self):
        with self.assertRaises(ValueError):
            h.raw_read(torch.zeros(1, 3, 2), torch.zeros(1, 3))

    def test_linear(self):
        sample = h.sample(359211, 5, 4)
        z = h.oracle()[sample.inputs.report]
        b = h.evidence(sample.inputs, h.oracle())
        raw = h.raw_read(z, b)[:, :, :, 0].sum(-1)
        ref = h.a.reference(b)
        mu = ref[:, :-1, :, 1].sum(-1)
        k = (h.a.DECAY * (1 + b * mu) / (1 + b.abs())).cumprod(1)
        scale = torch.cat((torch.ones_like(k[:, :1]), k), 1)
        torch.testing.assert_close(
            raw, scale * h.norm_factor(z) * h.direct(z, b), atol=1e-11, rtol=0
        )

    def test_future(self):
        x = h.sample(359212, 3, 5).inputs
        z = h.oracle()[x.report]
        b = h.evidence(x, h.oracle())
        y = h.raw_read(z, b)
        b[:, -1] *= -1
        torch.testing.assert_close(y[:, :-1], h.raw_read(z, b)[:, :-1])

    def test_calibration(self):
        z = h.calibration(359213, 64)
        self.assertTrue(((z[:, 0] + z[:, 1]).abs() < 1).all())
