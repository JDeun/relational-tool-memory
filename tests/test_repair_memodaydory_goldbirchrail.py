import unittest

import rtm_repair_memodaydory_goldbirchrail as own
import torch


class TestMemory(unittest.TestCase):
    def test_replay(self):
        z = own.study(range(428166001, 428166002))
        log = z["interaction"]
        self.assertEqual(log["name"], "opposite_bits")
        self.assertEqual(len(z["gold"]), 8)
        p = z["predictions"]
        for i, check in enumerate(z["checks"]):
            t = check[0]

            def pair(key, other, end=20, i=i, p=p):
                torch.testing.assert_close(
                    torch.tensor(p[key][i][:end], dtype=torch.float64),
                    torch.tensor(p[other][i][:end], dtype=torch.float64),
                    atol=1e-10,
                    rtol=0.0,
                )

            pair("triplet", "triplet_check")
            pair("triplet", "neutral", t + 2)
            pair("triplet", "instant", t + 3)
            pair("triplet", "first_only", t + 3)
            pair("no_first", "neutral", t + 3)
            if i // 2 % 2:
                pair("triplet", "neutral")
            if not z["damage"][i]:
                pair("triplet", "repair_triplet")
            signals = log["signals"]
            for k in range(t + 1, 20):
                for a, b in signals["theta"][i][k]:
                    self.assertAlmostEqual(a + b, 0.0)

    def test_parity(self):
        u = torch.full((1, 2, 1, 2), 0.25, dtype=torch.float64)
        w = u.new_full((1, 1, 2, 2), 0.5)
        edge = u.new_tensor([[[0.0], [1.0]]])
        feature = u.new_tensor([[[-1.0, 1.0]]])
        d, e = own.directions466(u, w, edge, feature)
        theta = u.new_tensor([[[0.25, -0.25]]])
        info = (u, w, d, e)
        for sign in [1, -1]:
            full = own.expand466(info, theta * sign)
            self.assertTrue(full.min() >= -1.0e-12)
            packed = own.dense466(full, edge, feature)
            result = own.Signed().coefficients(*packed[4:])
            torch.testing.assert_close(result, theta * sign)
            switched = full[:, 0] + full[:, 1].flip(-1)
            observed = switched[0, 0, :, 0]
            self.assertAlmostEqual(
                float((3 * observed[0] + observed[1]) / 2), (2 + sign) / 4
            )
