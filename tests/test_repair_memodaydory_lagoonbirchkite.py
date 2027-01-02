import unittest

import rtm_repair_memodaydory_lagoonbirchkite as m
import torch


class TestSelective(unittest.TestCase):
    def test_centered(self):
        x = torch.zeros((1, 2, 10, 2), dtype=torch.float64)
        x[0, 0, :2, :] = x.new_tensor([[0.2, 0.2], [0.3, 0.3]])
        h = torch.zeros_like(x)
        h[0, 0, :2, :] = x.new_tensor([[1.0, -1.0], [1.0, -1.0]])
        mask = torch.zeros((1, 10), dtype=torch.bool)
        tab = x.new_zeros((1, 20, 4))
        tab[:, :2, 0] = 1.0
        tab[:, 2:, 1] = 1.0
        w = x.new_zeros(60)
        w[30] = -30.0
        w[50] = 4.0
        eta, d, _, c = m.selective481(x, h, mask, tab, True, w, "live")
        z = x * (1.0 + 0.45 * d)
        self.assertAlmostEqual(float(z.sum()), 1.0)
        self.assertGreater(float(z[0, 0, 0].sum()), 0.5)
        self.assertAlmostEqual(float(z[0, 0, 0].sum()), float(0.4 + eta[0] * c[0, 0]))
        for role in ("nodir", "blind"):
            self.assertLess(
                float(m.selective481(x, h, mask, tab, True, w, role)[1].abs().max()),
                1e-12,
            )
        self.assertLess(
            float(
                m.selective481(x, torch.ones_like(h), mask, tab, True, w, "live")[1]
                .abs()
                .max()
            ),
            1e-12,
        )

    def test_run(self):
        data = m.study(range(458566001, 458566002))
        self.assertEqual(data["switch"]["method"], "selective")
        self.assertLess(data["stream_error"], 1.0e-10)
        self.assertEqual(len(data["switch"]["selective_log"][0][0]), 108)
        pred = data["predictions"]
        for i, (at, *_) in enumerate(data["checks"]):
            for name, expected in (
                ("skipfirst", "conditional473"),
                ("pulse", "switch"),
            ):
                p = pred[name + "_c481"][i][at + 1]
                q = pred[expected][i][at + 1]
                self.assertLess(
                    max(abs(x - y) for x, y in zip(p, q, strict=True)), 1.0e-10
                )
