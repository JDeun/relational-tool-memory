import unittest

import rtm_repair_memodaydory_pinefrostkite as m
import torch


class TestShared(unittest.TestCase):
    def test_uniform_tag(self):
        x = torch.zeros((1, 2, 10, 2), dtype=torch.float64)
        x[0, 0, 0] = x.new_tensor([0.45, 0.55])
        h = torch.full_like(x, 0.5)
        tab = x.new_zeros((1, 20, 4))
        tab[:, :, 0] = 1.0
        tab[:, 1, :2] = x.new_tensor([0.0, 1.0])
        mask = torch.zeros((1, 10), dtype=torch.bool)
        w = x.new_zeros(60)
        w[30] = -1.0
        w[50] = 2.0
        eta, _, _, c = m.score_c482(x, h, mask, tab, True, w, "live")
        self.assertGreater(float(0.45 + eta[0] * c[0, 0]), 0.5)
        pooled = m.score_c482(x, h, mask, tab, True, w, "pooled")
        torch.testing.assert_close(c, pooled[3])
        for role in ("centered", "nodir"):
            self.assertLess(
                float(m.score_c482(x, h, mask, tab, True, w, role)[3].abs().max()),
                1.0e-12,
            )
        self.assertLess(
            float(m.score_c482(x, h * 0.0, mask, tab, True, w, "live")[3].abs().max()),
            1.0e-12,
        )

    def test_run(self):
        data = m.study(range(460566001, 460566002))
        self.assertEqual(data["switch"]["method"], "absolute")
        self.assertLess(data["stream_error"], 1.0e-10)
        self.assertEqual(len(data["switch"]["absolute_log"][0][0]), 148)
        pred = data["predictions"]
        for i, (at, *_) in enumerate(data["checks"]):
            for name, expected in (
                ("skipfirst", "conditional473"),
                ("pulse", "switch"),
            ):
                p = pred[name + "_c482"][i][at + 1]
                q = pred[expected][i][at + 1]
                self.assertLess(
                    max(abs(x - y) for x, y in zip(p, q, strict=True)), 1.0e-10
                )
