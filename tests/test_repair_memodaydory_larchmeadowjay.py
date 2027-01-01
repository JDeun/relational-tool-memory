import unittest

import rtm_repair_memodaydory_larchmeadowjay as own
import torch


class Verify(unittest.TestCase):
    def test_timeline(self):
        z = own.study(range(426366001, 426366002))
        self.assertEqual(z["method"], "hold_lags")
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

                if h["conflict"][i][k]:
                    self.assertEqual(d["timing"][i][k], [0.0, 0.0])

    def test_first_active_conflict(self):
        r = torch.zeros((2, 7, 32), dtype=torch.float64)
        r[0, 4, -2:] = r.new_tensor([1.0, 4.0])
        r[0, 6, -2:] = r.new_tensor([-1.0, 4.0])
        flags = r.new_zeros(2, 7)
        flags[0, [2, 3, 5]] = 1.0
        proposed = r.new_zeros(2, 7, 4)
        proposed[:, :, 0] = 1.0
        proposed[0, 3] = r.new_tensor([0.0, 0.0, 1.0, 0.0])
        proposed[0, 5] = r.new_tensor([0.0, 0.0, 0.0, 1.0])
        first, free, off, on = own.split_actions465(
            r, {"conflict": flags, "proposed": proposed}, torch.tensor([0, 0])
        )
        self.assertEqual(first.nonzero().tolist(), [[0, 3]])
        self.assertEqual(free[0, 3, -2:].tolist(), [1.0, 4.0])
        self.assertTrue(torch.equal(free[:, 4:], r[:, 4:]))
        self.assertTrue(torch.equal(off[:, :4], r[:, :4]))
        self.assertTrue(torch.equal(on[:, :4], free[:, :4]))
        self.assertTrue(torch.equal(off[:, 4:], on[:, 4:]))
        self.assertFalse(on[0, 4:].any())
