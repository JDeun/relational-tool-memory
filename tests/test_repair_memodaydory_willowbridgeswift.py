import unittest

import rtm_repair_memodaydory_willowbridgeswift as own
import torch


class TestMemory(unittest.TestCase):
    def test_replay(self):
        z = own.study(range(430366001, 430366002))
        log = z["interaction"]
        self.assertEqual(log["name"], "robust")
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
                for row in signals["g"][i][k]:
                    self.assertAlmostEqual(sum(row), 0.0, places=10)
                for selected, errs in zip(signals["use"][i][k], signals["err"][i][k]):
                    self.assertEqual(len(errs), 7)
                    self.assertLessEqual(errs[int(selected)], min(errs) + 1.0e-14)

    def test_axis(self):
        g = torch.Generator().manual_seed(467101)

        def rand(*s):
            return torch.rand(*s, dtype=torch.float64, generator=g)

        state = rand(4, 9, 2, 10, 2)
        state /= state.sum((1, 2, 3, 4), keepdim=True)
        core = [0.0] * 7
        edge = own.edges466(state, core, rand(4, 3).round() * 2 - 1)
        u, w, d, row, inv, *_ = own.dense467(state, edge, core, "robust")
        for r in (row, inv):
            q = own.expand466(
                (u, w, d, r), state.new_tensor([1.0, -1.0]).expand(4, 2, 2)
            )
            self.assertTrue(q.min() >= -1.0e-12)
            own.close(q.sum(1), state.sum(1))
            own.close(q.sum(3), state.sum(3))
