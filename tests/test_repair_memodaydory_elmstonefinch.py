import unittest

import rtm_repair_memodaydory_elmstonefinch as m
import torch


class TestRanking(unittest.TestCase):
    def test_equal_agreement(self):
        x = torch.zeros((1, 2, 10, 2), dtype=torch.float64)
        x[0, 0, :2, :] = 0.25
        h = torch.zeros_like(x)
        h[0, 0, :2, :] = x.new_tensor([0.5, -0.5])
        p = x.new_tensor([[0.34, 0.36, 0.2, 0.1]])
        direction = x.new_tensor([[0.2, -0.175, -0.025, 0.0]])
        tab = p[:, None].repeat(1, 20, 1)
        tab[:, :2] += direction[:, None]
        tab[:, 2:4] -= direction[:, None]
        mask = torch.zeros((1, 10), dtype=torch.bool)
        w = x.new_zeros(60)
        w[30] = -6.0
        w[50] = 1.0
        old = m.prev.score482(x, h, mask, tab, True, w, "live")
        self.assertLess(float(old[3].abs().max()), 1.0e-12)
        eta, _, _, cov = m.score_b482(x, h, mask, tab, True, w, "live")
        self.assertEqual(int((p + eta[:, None] * cov).argmax(1)[0]), 0)
        d = m.ranking482(p, None, None, h, mask, tab, "live")
        inv = m.ranking482(p, None, None, h, mask, tab, "opposite")
        torch.testing.assert_close(d, -inv)
        self.assertEqual(
            float(
                m.ranking482(p * 0 + 0.25, None, None, h, mask, tab, "live").abs().max()
            ),
            0.0,
        )

    def test_run(self):
        data = m.study(range(460366001, 460366002))
        self.assertEqual(data["switch"]["method"], "ranking")
        self.assertLess(data["stream_error"], 1.0e-10)
        self.assertEqual(len(data["switch"]["ranking_log"][0][0]), 148)
        pred = data["predictions"]
        for i, (at, *_) in enumerate(data["checks"]):
            for name, expected in (
                ("skipfirst", "conditional473"),
                ("pulse", "switch"),
            ):
                p = pred[name + "_b482"][i][at + 1]
                q = pred[expected][i][at + 1]
                self.assertLess(
                    max(abs(x - y) for x, y in zip(p, q, strict=True)), 1.0e-10
                )
