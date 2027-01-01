import unittest

import rtm_repair_memodaydory_stonearchvireo as own
import torch


class TestHypothesis(unittest.TestCase):
    def test_replay(self):
        z = own.study(range(432166001, 432166002))
        e = z["early"]
        self.assertEqual(e["method"], "lift")
        self.assertEqual(len(z["gold"]), 8)
        p = z["predictions"]
        for i, check in enumerate(z["checks"]):
            t = check[0]

            def pair(k, l, end=20, i=i, p=p):
                torch.testing.assert_close(
                    torch.tensor(p[k][i][:end], dtype=torch.float64),
                    torch.tensor(p[l][i][:end], dtype=torch.float64),
                    atol=1.0e-10,
                    rtol=0.0,
                )

            pair("early", "early_check")
            pair("early", "triplet", 2)
            pair("early", "early_once", 3)
            pair("early", "early_exact", 3)
            pair("early_exact", "early_exact_head", t + 2)
            pair("early", "early_alone", t + 2)
            if not z["damage"][i]:
                pair("early", "repair_early")
            for j in range(t + 1):
                for label in ("live", "drop"):
                    q = e[label]["posterior"][i][j]
                    self.assertAlmostEqual(sum(q), 1.0, places=10)
                    self.assertGreater(min(e[label]["evidence"][i][j]), 0.0)

    def test_first_lift(self):
        g = torch.Generator().manual_seed(468021)

        def rand(*s):
            return torch.rand(*s, dtype=torch.float64, generator=g)

        p = rand(9, 2, 10, 2)
        p[0, 0] = 0.0
        p[1, :, :, 1] = 0.0
        p /= p.sum((1, 2, 3), keepdim=True)
        core = [0.0] * 7
        f = own.edges466(p, core, rand(9, 3).round() * 2 - 1)
        init = p.new_tensor(own.arena.base.MASS)[None, :, None, None, None] * p[:, None]
        swap = init * f[:, :, :, None, None]
        state = init - swap + swap.flip(-1)
        u = state.sum(3)
        w = own.arena.norm(state.sum(1), 2)
        own.close(own.expand467(own.lift468(u, w, f)), state)
