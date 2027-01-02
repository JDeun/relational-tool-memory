import unittest

import rtm_repair_memodaydory_rainmeadowhawk as own
import torch


class Verify(unittest.TestCase):
    def test_timeline(self):
        z = own.study(range(426566001, 426566002))
        self.assertEqual(z["method"], "joint_lags")
        self.assertEqual(len(z["gold"]), 8)
        d = z["log"]
        for i, c in enumerate(z["checks"]):
            t = c[0]
            self.assertEqual(d["timing"][i][t + 1], [0.0, 0.0])
            self.assertEqual(len(d["ledger"][i]), 19 - t)
            p = z["predictions"]

            def pair(key, other, end=20, i=i, p=p):
                torch.testing.assert_close(
                    torch.tensor(p[key][i][:end], dtype=torch.float64),
                    torch.tensor(p[other][i][:end], dtype=torch.float64),
                    atol=1e-10,
                    rtol=0.0,
                )

            pair("updated", "updated_external")
            pair("once", "common")
            pair("updated", "recent", t + 4)
            pair("updated", "output_gate", t + 3)
            pair("updated", "output_d", t + 3)
            if i // 2 % 2:
                pair("updated", "neutral")
            if not z["damage"][i]:
                pair("updated", "repair_updated")
            h = d["signals"]
            for k in range(t + 2, 20):
                a, b = h["joint"][i][k]
                self.assertAlmostEqual(sum(a) + sum(b), 1.0)
                if k == t + 2:
                    self.assertEqual(a, b)
                self.assertTrue(
                    all(
                        abs(x + y - v) < 1.0e-12
                        for x, y, v in zip(a, b, h["belief"][i][k])
                    )
                )

    def test_crossed(self):
        a = torch.tensor([[0.5, 0.5, 0.9, 0.2]], dtype=torch.float64)
        b = a.new_tensor([[0.5, 0.5, 0.1, 0.8]])
        prior = a.new_full((1, 2, 4), 0.125)
        _, q = own.joint_update465(prior, a, b, torch.tensor([2]), "joint")
        for x, y, nums in ((a, b, [75, 75, 107, 93]), (b, a, [75, 75, 43, 57])):
            _, post = own.joint_update465(q, x, y, torch.tensor([3]), "joint")
            torch.testing.assert_close(post.sum(1), a.new_tensor([nums]) / sum(nums))
            _, reset = own.joint_update465(q, x, y, torch.tensor([3]), "reset")
            torch.testing.assert_close(reset.sum(1), prior.sum(1))
