import math
import unittest

import rtm_repair_memodaydory_dappledgroveauk as m
import torch


class TestSigned(unittest.TestCase):
    def test_contrast(self):
        x = torch.zeros((1, 2, 10, 2), dtype=torch.float64)
        mask = torch.zeros((1, 10), dtype=torch.bool)
        mask[0, 3] = True
        h, g = x.clone(), x.clone()
        for y, left, right in ((x, 0.5, 0.5), (h, 0.5, -0.5)):
            y[0, 0, 1, 0] = left
            y[0, 1, 3, 1] = right
        table = x.new_zeros((1, 20, 4))
        table[:, :, 0] = 1.0
        w = x.new_zeros(60)
        for dense in (True, False):

            def run(role, weights, dense=dense):
                return m.first_c484(x, h, g, mask, table, dense, role, weights, None)

            torch.testing.assert_close(run("live", w), g)
            u = w.clone()
            u[40] = u[50] = 1.0
            r = run("live", u)
            self.assertAlmostEqual(
                float(r[0, 0, 1, 0]),
                0.5 * math.tanh(8.0) * math.tanh(2.0 * math.tanh(1.0)),
            )
            self.assertAlmostEqual(float((x * r).sum()), 0.0)
            torch.testing.assert_close(r, -run("firstflip", u))
            for key in ("firstscore", "pairwise", "wire"):
                torch.testing.assert_close(run(key, u), g)

    def test_study(self):
        data = m.study(range(464566001, 464566002))
        self.assertEqual(data["switch"]["method"], "paired")
        self.assertLess(data["stream_error"], 1.0e-10)
        self.assertEqual(len(data["switch"]["paired_log"][0][0]), 148)
        pred = data["predictions"]
        for i, (at, *_) in enumerate(data["checks"]):
            for name in (
                "switch",
                "pastonly_c484",
                "skipfirst_c484",
                "skipread_c484",
                "firstflip_c484",
                "alternate_c484",
                "firstscore_c484",
                "firsttag_c484",
            ):
                x = pred[name][i][at + 1]
                y = pred["conditional473"][i][at + 1]
                self.assertLess(
                    max(abs(a - b) for a, b in zip(x, y, strict=True)), 1.0e-10
                )
            for p, q in zip(
                pred["zero_c484"][i], pred["conditional473"][i], strict=True
            ):
                self.assertLess(
                    max(abs(a - b) for a, b in zip(p, q, strict=True)), 1.0e-10
                )
