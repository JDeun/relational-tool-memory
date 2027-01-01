import unittest

import rtm_repair_memodaydory_ferncreekibis as own
import torch


class Verify(unittest.TestCase):
    def test_branch(self):
        z = own.study(range(420366001, 420366002))
        self.assertEqual(z["method"], "evidence")
        self.assertEqual(len(z["gold"]), 8)
        p = z["predictions"]
        for i, c in enumerate(z["checks"]):
            t = c[0]
            self.assertEqual(len(z["log"]["ledger"][i]), 19 - t)
            self.assertEqual(len(z["paths"][i]), t - 1)

            def row(name, i=i):
                return torch.tensor(p[name][i], dtype=torch.float64)

            torch.testing.assert_close(
                row("updated"), row("updated_external"), atol=1e-10, rtol=0.0
            )
            torch.testing.assert_close(
                row("updated")[: t + 3],
                row("output_gate")[: t + 3],
                atol=1e-10,
                rtol=0.0,
            )
            self.assertEqual(len(z["log"]["r"][i]), 32)
            torch.testing.assert_close(
                row("updated")[: t + 2], row("neutral")[: t + 2], atol=1e-10, rtol=0.0
            )
            if z["damage"][i] == 0:
                self.assertEqual(p["updated"][i], p["repair_updated"][i])

            log = z["log"]
            weights = torch.tensor(log["signals"]["belief"][i], dtype=torch.float64)
            scores = torch.tensor(log["signals"]["evidence"][i], dtype=torch.float64)
            rate = torch.tensor(log["timing"][i], dtype=torch.float64)
            torch.testing.assert_close(weights[t + 1], weights.new_full((4,), 0.25))
            torch.testing.assert_close(
                own.normalize(weights[t + 1 : -1] * scores[t + 2 :]), weights[t + 2 :]
            )
            torch.testing.assert_close(
                rate[t + 1 :], own.act(own.Policy().choose(weights[t + 1 :]))
            )

    def test_components(self):
        x = torch.eye(4, dtype=torch.float64)
        law = torch.cat((x, x.mean(0, keepdim=True)), 0)
        own.close(
            own.act(law),
            x.new_tensor([[0.0, 0.0], [0.0, 4.0], [1.0, 4.0], [-1.0, 4.0], [0.0, 3.0]]),
        )
        b = x.new_tensor([[[0.2, 0.1], [0.3, 0.4]]])
        f = x.new_tensor([[[0.2, 0.8], [0.3, 0.1]]])
        m = x.new_full((1, 10), 0.1)
        h = x.new_tensor([[[-1.0, 1.0] * 5] * 2])
        wires = m[:, None, :, None].expand(1, 2, 10, 2)
        basis, amp = own.factor462(b, f, wires)
        obs = wires.clone()
        obs[:, 1, 1, 0] = 1.0
        val = own.expert_weights462(basis, amp, m, h, obs)
        self.assertGreater(float(val[0, 2]), float(val[0, 3]))
        self.assertAlmostEqual(float(val[0, 2] + val[0, 3]), 2 * float(val[0, 1]))
        for p in law:
            joint = own.active462(basis, amp, m, h, p[None])
            self.assertAlmostEqual(float(joint.sum()), 1.0)
            self.assertAlmostEqual(float((joint * obs).sum()), float(val[0] @ p))
