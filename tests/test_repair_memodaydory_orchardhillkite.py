import unittest

import rtm_repair_memodaydory_orchardhillkite as m
import torch


class TestGroups(unittest.TestCase):
    def test_cross_wire(self):
        x = torch.zeros((1, 2, 10, 2), dtype=torch.float64)
        mask = torch.zeros((1, 10), dtype=torch.bool)
        mask[0, 3] = True
        h, g = x.clone(), x.clone()
        for y, left, right in ((x, 0.4, 0.6), (h, -1.0 / 3.0, 0.5), (g, -0.9, 0.9)):
            y[0, 0, 1, 0] = left
            y[0, 1, 3, 1] = right
        table = x.new_zeros((1, 20, 4))
        table[:, :, 0] = 1.0
        for dense in (True, False):
            r = m.first_b484(x, h, g, mask, table, dense, "live", None, None)
            out = x * (1.0 + 0.45 * r)
            self.assertAlmostEqual(float(out[0, 0, 1, 0]), 0.562)
            self.assertAlmostEqual(float(out[0, 1, 3, 1]), 0.438)
            rp = m.first_b484(x, h, g, mask, table, dense, "pairwise", None, None)
            torch.testing.assert_close(rp, torch.zeros_like(rp))
            other = table.clone()
            other[0, 6] = x.new_tensor([0.99, 0.01, 0.0, 0.0])
            torch.testing.assert_close(
                rp, m.first_b484(x, h, g, mask, other, dense, "live", None, None)
            )

    def test_study(self):
        data = m.study(range(464366001, 464366002))
        self.assertEqual(data["switch"]["method"], "classes")
        self.assertLess(data["stream_error"], 1.0e-10)
        self.assertEqual(len(data["switch"]["classes_log"][0][0]), 148)
        pred = data["predictions"]
        for i, (at, *_) in enumerate(data["checks"]):
            for name in (
                "switch",
                "pastonly_b484",
                "skipfirst_b484",
                "skipread_b484",
                "firstflip_b484",
                "alternate_b484",
                "firstscore_b484",
                "firsttag_b484",
            ):
                x = pred[name][i][at + 1]
                y = pred["conditional473"][i][at + 1]
                self.assertLess(
                    max(abs(a - b) for a, b in zip(x, y, strict=True)), 1.0e-10
                )
            for p, q in zip(
                pred["zero_b484"][i], pred["conditional473"][i], strict=True
            ):
                self.assertLess(
                    max(abs(a - b) for a, b in zip(p, q, strict=True)), 1.0e-10
                )
