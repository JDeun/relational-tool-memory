import unittest

import rtm_repair_memodaydory_orchardcloudauk as own
import torch


class TestStages(unittest.TestCase):
    def test_replay(self):
        z = own.study(range(434166001, 434166002))
        e = z["stage"]
        self.assertEqual(e["method"], "phase")
        self.assertEqual(len(z["gold"]), 8)
        p = z["predictions"]
        for i, check in enumerate(z["checks"]):
            t = check[0]
            for k, end in (
                ("stage_check", 20),
                ("stage_drop", 2),
                ("stage_first", 3),
                ("stage_full", 3),
                ("stage_wire", 3),
                ("phase112", 1),
                ("always468", 1),
                ("repair_stage", 0 if z["damage"][i] else 20),
            ):
                torch.testing.assert_close(
                    torch.tensor(p["stage"][i][:end], dtype=torch.float64),
                    torch.tensor(p[k][i][:end], dtype=torch.float64),
                    atol=1.0e-10,
                    rtol=0.0,
                )
            for j in range(t + 1):
                q = e["hist"][i][j]
                self.assertAlmostEqual(sum(v[0] for v in q), 1.0, places=10)
                self.assertGreater(min(min(v[1:]) for v in q), 0.0)

    def test_delayed_difference(self):
        p = torch.zeros(2, 28, 2, dtype=torch.float64)
        p[0, 2, 0] = p[1, 20, 0] = 1.0
        for t in range(3):
            a, b = own.read_phase469(p)
            self.assertAlmostEqual(
                float((a - b).abs().sum()) / 2, 0.0027 if t == 2 else 0.0, places=12
            )
            p = own.advance_phase469(p, p.new_full((2,), 0.06), p.new_full((2,), 0.09))
