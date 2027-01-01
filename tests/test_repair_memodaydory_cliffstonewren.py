import unittest

import rtm_repair_memodaydory_cliffstonewren as m
import torch


class TestSwitching(unittest.TestCase):
    def test_filter(self):
        z = m.study(range(440366001, 440366002))
        self.assertEqual(z["switch"]["method"], "phase_walk")
        self.assertEqual(len(z["gold"]), 8)
        p = z["predictions"]
        for i in range(8):
            for key, end in [
                ("out_b472", 1),
                ("switch_check", 20),
                ("repair_switch", 0 if z["damage"][i] else 20),
                ("equal_b472", 2),
            ]:
                torch.testing.assert_close(
                    torch.tensor(p["switch"][i][:end], dtype=torch.float64),
                    torch.tensor(p[key][i][:end], dtype=torch.float64),
                    rtol=0.0,
                    atol=1.0e-10,
                )

    def test_restart(self):
        x = torch.arange(224, dtype=torch.float64).view(2, 2, 28, 2)
        x[0] = 0.0
        table = m.return_table(x)
        v = torch.arange(80, dtype=x.dtype).view(2, 2, 10, 2)
        m.close(m.project(m.uplift(v, table)), v)
        self.assertTrue(torch.isfinite(table).all())
        self.assertGreater(float((table[0] - table[1]).abs().max()), 0.01)
