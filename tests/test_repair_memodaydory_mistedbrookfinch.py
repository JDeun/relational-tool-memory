import unittest

import rtm_repair_memodaydory_mistedbrookfinch as m
import torch


class TestTrust(unittest.TestCase):
    def test_trust(self):
        x = torch.zeros((2, 2, 10, 2), dtype=torch.float64)
        x[:, 0, 0] = x.new_tensor([0.45, 0.55])
        h = torch.zeros_like(x)
        h[0, 0, 0] = x.new_tensor([1.0, -1.0])
        h[1] = -h[0]
        w = x.new_zeros(60)
        w[0] = w[50] = 1.0

        def value(role):
            return m.gate483(x, h, x.new_ones(2), w, role)

        q = value("live")
        self.assertLess(float(q[0]), 0.5)
        self.assertGreater(float(q[1]), 0.5)
        torch.testing.assert_close(q + value("invertgate"), value("always"))
        torch.testing.assert_close(value("flatgate"), value("scoreonly"))
        torch.testing.assert_close(value("nohistory"), 0.5 * value("always"))

    def test_study(self):
        data = m.study(range(462566001, 462566002))
        self.assertEqual(data["switch"]["method"], "gated")
        self.assertLess(data["stream_error"], 1.0e-10)
        self.assertEqual(len(data["switch"]["gated_log"][0][0]), 148)
        pred = data["predictions"]
        for i, (at, *_) in enumerate(data["checks"]):
            for name in ("constant", "independent", "zero"):
                for p, q in zip(
                    pred[name + "_c483"][i], pred["conditional473"][i], strict=True
                ):
                    self.assertLess(
                        max(abs(x - y) for x, y in zip(p, q, strict=True)), 1.0e-10
                    )
            p = pred["skipfirst_c483"][i][at + 1]
            q = pred["conditional473"][i][at + 1]
            self.assertLess(max(abs(x - y) for x, y in zip(p, q, strict=True)), 1.0e-10)
