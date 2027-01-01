import unittest

import rtm_repair_memodaydory_frostorchardchat as own
import torch


class TestSwitch(unittest.TestCase):
    def test_replay(self):
        z = own.study(range(436566001, 436566002))
        e = z["switch"]
        self.assertEqual(e["method"], "assign")
        self.assertEqual(len(z["gold"]), 8)
        p = z["predictions"]
        for i, check in enumerate(z["checks"]):
            t = check[0]
            for k, end in (
                ("switch_check", 20),
                ("static469", 2),
                ("answer_odds469", 2),
                ("revisit_b470", 3),
                ("pooled_c470", t + 2),
                ("compact_b470", t + 2),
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

    def test_flow(self):
        g = torch.Generator().manual_seed(470097)
        x = own.normalize(torch.rand(7, 12, generator=g, dtype=torch.float64))
        a = own.assign470(x, "sorted")
        b = own.assign470(x, "pooled")
        mass = x.reshape(7, 6, 2).sum(2)
        own.close((mass * a).sum(1), (mass * b).sum(1))
        self.assertGreater(float((a - b).abs().max()), 0.4)
