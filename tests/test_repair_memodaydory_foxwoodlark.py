import unittest

import rtm_repair_memodaydory_foxwoodlark as own
import torch


class TestMemory(unittest.TestCase):
    def test_replay(self):
        z = own.study(range(428566001, 428566002))
        log = z["interaction"]
        self.assertEqual(log["name"], "trust_interaction")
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
                v = signals["weight"][i][k]
                self.assertIn(v, (0.0, 1.0))
                if signals["count"][i][k] == 0:
                    self.assertEqual(v, 1.0)
                if not v:
                    self.assertEqual(signals["theta"][i][k], [[0.0, 0.0], [0.0, 0.0]])

    def test_reopen(self):
        values = torch.tensor([0.5], dtype=torch.float64)
        count = torch.zeros_like(values)
        for off, on, w in (
            (0.0, 0.0, 1.0),
            (0.9, 0.1, 0.0),
            (0.5, 0.5, 0.0),
            (0.1, 0.9, 1.0),
        ):
            values, count, weight = own.refresh466(
                values, count, values.new_tensor([off]), values.new_tensor([on]), "hard"
            )
            self.assertEqual(float(weight[0]), w)
        self.assertEqual(float(count[0]), 2.0)
        self.assertAlmostEqual(float(values[0]), 27 / 34)
