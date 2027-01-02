import unittest

import rtm_repair_memodaydory_ambleseaauk as m
import torch


class TestInteraction(unittest.TestCase):
    def test_center(self):
        x = torch.zeros((1, 2, 10, 2), dtype=torch.float64)
        x[0, 0, :3, 0] = x.new_tensor([0.34, 0.15, 0.51])
        h = torch.zeros_like(x)
        h[0, 0, :3, 0] = x.new_tensor([0.9, -0.9, -0.3])
        g = torch.where(x > 0.25, 0.9 * torch.ones_like(x), -0.9 * torch.ones_like(x))
        for dense in (True, False):

            def score(tag, read, role="live", dense=dense):
                d = m.pair483(x, tag, read, dense, role)
                return x * (1.0 + 0.45 * m.change483(x, d, role))

            y = score(h, g)
            self.assertAlmostEqual(float(y.sum()), 1.0)
            self.assertAlmostEqual(float(y[0, 0, :2, 0].sum()), 0.509147185)
            torch.testing.assert_close(x, score(h, torch.ones_like(g)))
            torch.testing.assert_close(x, score(torch.ones_like(h), g))
            torch.testing.assert_close(x, score(h, g, "independent"))

    def test_study(self):
        data = m.study(range(462166001, 462166002))
        self.assertEqual(data["switch"]["method"], "interaction")
        self.assertLess(data["stream_error"], 1.0e-10)
        self.assertEqual(len(data["switch"]["interaction_log"][0][0]), 148)
        pred = data["predictions"]
        for i, (at, *_) in enumerate(data["checks"]):
            for name in ("constant", "independent", "zero"):
                for p, q in zip(
                    pred[name + "_a483"][i], pred["conditional473"][i], strict=True
                ):
                    self.assertLess(
                        max(abs(x - y) for x, y in zip(p, q, strict=True)), 1.0e-10
                    )
            p = pred["skipfirst_a483"][i][at + 1]
            q = pred["conditional473"][i][at + 1]
            self.assertLess(max(abs(x - y) for x, y in zip(p, q, strict=True)), 1.0e-10)
