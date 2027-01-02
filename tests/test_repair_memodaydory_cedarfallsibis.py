import unittest

import rtm_repair_memodaydory_cedarfallsibis as m
import torch


class TestMerge(unittest.TestCase):
    def test_filter(self):
        z = m.study(range(440566001, 440566002))
        self.assertEqual(z["switch"]["method"], "merged")
        self.assertEqual(len(z["gold"]), 8)
        p = z["predictions"]
        for i in range(8):
            for key, end in [
                ("phase_b472", 2),
                ("switch_check", 20),
                ("repair_switch", 0 if z["damage"][i] else 20),
                ("fixed_c472", 2),
            ]:
                torch.testing.assert_close(
                    torch.tensor(p["switch"][i][:end], dtype=torch.float64),
                    torch.tensor(p[key][i][:end], dtype=torch.float64),
                    rtol=0.0,
                    atol=1.0e-10,
                )

    def test_phase(self):
        x = torch.zeros((2, 2, 28, 2), dtype=torch.float64)
        x[0, 0, :3, 0] = 7.0 / 24.0
        x[1, 0, 9:12, 0] = 7.0 / 24.0
        x[:, 0, 19, 0] = 1.0 / 8.0
        visible = m.project(x)
        m.close(visible[0], visible[1])
        y = x.clone()
        y[:, :, m.LABEL == 0] *= 1.5
        updated = y / y.flatten(1).sum(1)[:, None, None, None]
        rates = x.new_tensor([[0.06, 0.09, 0.42]] * 2)
        h, d = m.move_c472(updated, rates, m.return_table(x), "switch")
        m.close(d[0], d[1])
        probs = m.project(h).sum((1, 3))
        m.close(
            probs[:, :3],
            x.new_tensor([[2058.0, 2042.0, 1400.0], [2037.0, 2063.0, 1400.0]]) / 5500,
        )
        self.assertEqual(probs.argmax(1).tolist(), [0, 1])
