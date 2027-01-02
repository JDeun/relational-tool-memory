import unittest

import rtm_repair_memodaydory_heathridgefinch as m
import torch


class TestWithin(unittest.TestCase):
    def test_hidden_transfer(self):
        x = torch.zeros((1, 2, 10, 2), dtype=torch.float64)
        h, g = x.clone(), x.clone()
        mask = torch.zeros((1, 10), dtype=torch.bool)
        mask[0, 3] = True
        for table, left, right in ((x, 0.4, 0.6), (h, -1.0 / 3.0, 0.5), (g, -0.9, 0.9)):
            table[0, 0, 3, 0] = left
            table[0, 1, 3, 1] = right
        for dense in (True, False):
            dev = m.first_a484(x, h, g, mask, dense, "live", None, None)
            y = x * (1.0 + 0.45 * dev)
            self.assertAlmostEqual(float(y.sum()), 1.0)
            self.assertAlmostEqual(float(y[0, 0, 3, 0]), 0.562)
            self.assertAlmostEqual(float(y[0, 1, 3, 1]), 0.438)
            torch.testing.assert_close(
                -dev, m.first_a484(x, h, g, mask, dense, "firstflip", None, None)
            )
            torch.testing.assert_close(
                torch.zeros_like(dev),
                m.first_a484(x, h, g, ~mask, dense, "live", None, None),
            )

    def test_study(self):
        data = m.study(range(464166001, 464166002))
        self.assertEqual(data["switch"]["method"], "within")
        self.assertLess(data["stream_error"], 1.0e-10)
        self.assertEqual(len(data["switch"]["within_log"][0][0]), 148)
        pred = data["predictions"]
        for i, (at, *_) in enumerate(data["checks"]):
            for name in (
                "switch",
                "pastonly_a484",
                "skipfirst_a484",
                "skipread_a484",
                "firstflip_a484",
                "alternate_a484",
                "firstscore_a484",
                "firsttag_a484",
            ):
                x = pred[name][i][at + 1]
                y = pred["conditional473"][i][at + 1]
                self.assertLess(
                    max(abs(a - b) for a, b in zip(x, y, strict=True)), 1.0e-10
                )
            for p, q in zip(
                pred["zero_a484"][i], pred["conditional473"][i], strict=True
            ):
                self.assertLess(
                    max(abs(a - b) for a, b in zip(p, q, strict=True)), 1.0e-10
                )
