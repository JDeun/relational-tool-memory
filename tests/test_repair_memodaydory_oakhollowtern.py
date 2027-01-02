import unittest

import rtm_repair_memodaydory_oakhollowtern as own
import torch


class Verify(unittest.TestCase):
    def test_timeline(self):
        z = own.study(range(426166001, 426166002))
        self.assertEqual(z["method"], "both_lags")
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
                x = h["current"][i][k]
                y = h["delayed"][i][k]
                target = x if k == t + 2 else [(a + b) / 2 for a, b in zip(x, y)]
                self.assertTrue(
                    all(
                        abs(a - b) < 1.0e-12
                        for a, b in zip(target, h["evidence"][i][k])
                    )
                )

    def test_first_and_opposed(self):
        now = torch.tensor([[0.5, 0.5, 0.9, 0.2]] * 2, dtype=torch.float64)
        old = now.new_tensor([[0.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.1, 0.8]])
        age = torch.tensor([1, 2])
        score, prob, choice, used, conflict = own.lag_update465(
            now.new_full((2, 4), 0.25), now, old, age, "mean"
        )
        self.assertEqual(conflict.tolist(), [False, True])
        torch.testing.assert_close(score[0], now[0])
        torch.testing.assert_close(prob[1], now.new_full((4,), 0.25))
        self.assertEqual(used.argmax(1).tolist(), [2, 0])
        torch.testing.assert_close(choice, used)
