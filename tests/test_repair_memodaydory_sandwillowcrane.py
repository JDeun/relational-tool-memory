import unittest

import rtm_repair_memodaydory_sandwillowcrane as m
import torch


class TestSelected(unittest.TestCase):
    def test_study(self):
        z = m.study(range(444366001, 444366002))
        self.assertEqual(z["switch"]["method"], "selected")
        p = z["predictions"]
        for i, j in enumerate(z["switch"]["single_pick"]):
            self.assertEqual(p["switch"][i], p["record" + str(j) + "_b474"][i])
            if not z["damage"][i]:
                self.assertEqual(p["switch"][i], p["repair_switch"][i])

    def test_sensitivity(self):
        f = torch.arange(1, 7, dtype=torch.float64).view(1, 6) / 21
        x = torch.linspace(0.01, 1, 672, dtype=f.dtype).view(1, 6, 2, 28, 2)
        x = x / x.flatten(2).sum(2)[:, :, None, None, None]
        pair, mask, _, pick, score = m.select474((f, x))
        mass = m.project(pair[1])
        p = pair[0][:, 1]
        expected = (mass[:, 0] - mass[:, 1]).flatten(1).abs().sum(1) * p * (1 - p)
        m.close(expected, score[0, pick])
        feat = m.features474(pair[0], pair[0], pair[0], torch.zeros_like(mask), mask)
        self.assertEqual(m.live474(feat, m.a.init(60), 0).abs().max().item(), 0.0)
        self.assertEqual(m.select474((f, x[:, :1].expand_as(x)))[3].item(), 0)
