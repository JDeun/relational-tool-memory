import unittest

import rtm_repair_memodaydory_whitetreefalcon as m
import torch


class TestSpeed(unittest.TestCase):
    def test_study(self):
        z = m.study(range(444566001, 444566002))
        self.assertEqual(z["switch"]["method"], "speed")
        p = z["predictions"]
        for key in ("still_c474", "erase_c474"):
            m.close(
                torch.tensor(p["conditional473"], dtype=torch.float64),
                torch.tensor(p[key], dtype=torch.float64),
            )
        for i in range(8):
            if not z["damage"][i]:
                self.assertEqual(p["switch"][i], p["repair_switch"][i])

    def test_moment(self):
        x = torch.arange(1, 481, dtype=torch.float64).reshape(2, 6, 2, 10, 2)
        x = x / x.flatten(1).sum(1)[:, None, None, None, None]
        r = x.new_tensor([[0.9, 0.3, 0.6], [0.08, 0.04, 0.45]])
        g = x.new_tensor([0.5, 0.82])
        ab = torch.linspace(0.1, 0.45, 36, dtype=x.dtype).view(2, 2, 9)
        direction = m.init(60)[:12].view(2, 6)
        s, rho = m.speed474(x, r, direction, "live")
        result = m.mix474(x, ab, r, g, rho, "live")[0]
        m.covariance474(x, ab, r, g, s, result)
        fixed = m.mix474(x, ab, r, g, torch.ones_like(rho), "live")[0]
        self.assertGreater(float((fixed - result).sum(1).abs().max()), 1.0e-10)
        pooled = x.sum(1, keepdim=True) * x.flatten(2).sum(2)[:, :, None, None, None]
        m.close(fixed.sum(1), m.mix474(pooled, ab, r, g, rho, "live")[0].sum(1))
        self.assertGreaterEqual(float(result.min()), 0.0)
