import unittest

import rtm_repair_memodaydory_berrycrestlark as m
import torch


class TestScale(unittest.TestCase):
    def test_rescale(self):
        x = torch.zeros((1, 2, 10, 2), dtype=torch.float64)
        x[0, 0, 0] = x.new_tensor([0.45, 0.55])
        h = torch.zeros_like(x)
        h[0, 0, 0] = x.new_tensor([1.0, -1.0])
        for dense in (True, False):
            d = m.prev.pair483(x, h, h, dense, "live")
            change = m.change_b483(x, d, "live")
            y = x * (1.0 + 0.45 * change)
            self.assertLessEqual(float(change.abs().max()), 1.0)
            self.assertAlmostEqual(float(y.sum()), 1.0)
            self.assertAlmostEqual(float(y[0, 0, 0, 0]), 0.6525)
            y = x * (1.0 + 0.45 * m.change_b483(x, d, "fixed"))
            self.assertAlmostEqual(float(y[0, 0, 0, 0]), 0.4611375)
            d = m.prev.pair483(x, h, h, dense, "independent")
            torch.testing.assert_close(
                x, x * (1.0 + 0.45 * m.change_b483(x, d, "independent"))
            )

    def test_study(self):
        data = m.study(range(462366001, 462366002))
        self.assertEqual(data["switch"]["method"], "normalized")
        self.assertLess(data["stream_error"], 1.0e-10)
        self.assertEqual(len(data["switch"]["normalized_log"][0][0]), 148)
        pred = data["predictions"]
        for i, (at, *_) in enumerate(data["checks"]):
            for name in ("constant", "independent", "zero"):
                for p, q in zip(
                    pred[name + "_b483"][i], pred["conditional473"][i], strict=True
                ):
                    self.assertLess(
                        max(abs(x - y) for x, y in zip(p, q, strict=True)), 1.0e-10
                    )
            p = pred["skipfirst_b483"][i][at + 1]
            q = pred["conditional473"][i][at + 1]
            self.assertLess(max(abs(x - y) for x, y in zip(p, q, strict=True)), 1.0e-10)
