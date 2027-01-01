import unittest

import rtm_repair_memodaydory_fieldcedarauk as own
import torch


class TestSwitch(unittest.TestCase):
    def test_replay(self):
        z = own.study(range(436166001, 436166002))
        e = z["switch"]
        self.assertEqual(e["method"], "persist")
        self.assertEqual(len(z["gold"]), 8)
        p = z["predictions"]
        for i, check in enumerate(z["checks"]):
            t = check[0]
            for k, end in (
                ("switch_check", 20),
                ("static469", 2),
                ("answer_odds469", 2),
                ("switch_erase", 3),
                ("switch_full", 3),
                ("repair_switch", 0 if z["damage"][i] else 20),
            ):
                torch.testing.assert_close(
                    torch.tensor(p["switch"][i][:end], dtype=torch.float64),
                    torch.tensor(p[k][i][:end], dtype=torch.float64),
                    atol=1.0e-10,
                    rtol=0.0,
                )
            for j, signal in enumerate(e["hist"][i]):
                self.assertAlmostEqual(
                    sum(value for value, _ in signal), 1.0, places=10
                )
                self.assertEqual(sum(v > 0 for _, v in signal), 12 if j <= t else 2)

    def test_duration(self):
        def next_bit(p):
            g = 0.5
            for y in (1, 1, 0):
                w = g * (0.8 if y else 0.2)
                v = (1 - g) * (0.24 if y else 0.76)
                g = (p * w + (1 - p) * v) / (w + v)
            return g * 0.8 + (1 - g) * 0.24

        self.assertGreater(min(next_bit(0.5), next_bit(1)), 0.5)
        self.assertLess(next_bit(0.75), 0.5)
