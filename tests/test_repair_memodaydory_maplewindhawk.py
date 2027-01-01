import unittest

import rtm_repair_memodaydory_maplewindhawk as own
import torch


class TestStages(unittest.TestCase):
    def test_replay(self):
        z = own.study(range(434566001, 434566002))
        e = z["stage"]
        self.assertEqual(e["method"], "track")
        self.assertEqual(len(z["gold"]), 8)
        p = z["predictions"]
        for i, check in enumerate(z["checks"]):
            t = check[0]
            for k, end in (
                ("stage_check", 20),
                ("static469", 2),
                ("remove469", 2),
                ("adaptive_full469", 3),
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

            import math

            a = b = c = 0.0
            for lo, hi, total, g in e["ledger"][i]:
                a += math.log(lo)
                b += math.log(hi)
                c += math.log(total)
                self.assertAlmostEqual(g, 1.0 / (1.0 + math.exp(a - b)), places=9)
                self.assertLessEqual(max(a, b) - c, math.log(2.0) + 1.0e-10)

    def test_even_flip(self):
        g = torch.Generator().manual_seed(469089)

        def rand(*s):
            return torch.rand(*s, dtype=torch.float64, generator=g)

        p = rand(7, 2, 28, 2)
        p /= p.sum((1, 2, 3), keepdim=True)
        edge = own.edges466(p, [0.0] * 7, rand(7, 3).round() * 2 - 1)
        weight = p.new_full((7,), 5 / 9)
        pi = p.new_tensor(own.arena.base.MASS)
        alpha = weight[:, None, None] * edge + (1.0 - weight[:, None, None]) * 0.6
        own.close((alpha * pi[None, :, None]).sum(1), p.new_full((7, 2), 0.5))
        x = pi[None, None, :, None, None].expand(7, 1, 9, 2, 2)
        y = p[:, None]
        swap = x * alpha[:, None, :, :, None]
        a = torch.cat((x - swap, swap.flip(-1)), 1)
        b = torch.cat((y, y.flip(-1)), 1)
        state = own.initial469(a, b, edge, weight)
        own.close(own.expand467(state), torch.einsum("brcsi,brski->bcski", a, b))
