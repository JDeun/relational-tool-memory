import unittest

import rtm_repair_memodaydory_bluewillowskylark as m
import torch


class TestConditional(unittest.TestCase):
    def test_filter(self):
        z = m.study(range(442166001, 442166002))
        self.assertEqual(z["switch"]["method"], "conditional")
        self.assertEqual(len(z["gold"]), 8)
        p = z["predictions"]
        for i in range(8):
            for k, n in (
                ("switch_check", 20),
                ("repair_switch", 0 if z["damage"][i] else 20),
                ("merge472", 20 if i // 2 % 2 else 1),
            ):
                torch.testing.assert_close(
                    torch.tensor(p["switch"][i][:n], dtype=torch.float64),
                    torch.tensor(p[k][i][:n], dtype=torch.float64),
                    rtol=0.0,
                    atol=1.0e-10,
                )

    def test_transport(self):
        raw = torch.arange(1, 225, dtype=torch.float64).reshape(2, 2, 28, 2)
        raw /= raw.flatten(1).sum(1)[:, None, None, None]
        table = m.return_table(raw)
        x = m.project(raw)
        x[0, :, 3, :] = 0.0
        rates = x.new_tensor([[0.06, 0.09, 0.42], [0.2, 0.15, 0.5]])
        h, d, first, mid = m.distribute473(x, m.compact473(table), rates)
        full = m.uplift(x, table)
        a, b = m.prev.dense_move472(full[:, None], rates)
        m.close(m.project(a[:, 0]), h)
        m.close(b[:, 0], d)
        m.close(first[:, :, m.K], a[:, 0, :, :9])
        m.close(mid[:, :, m.FIRST], a[:, 0, :, 9:18])
