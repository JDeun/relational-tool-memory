import unittest

import rtm_repair_memodaydory_oakmeadowrail as own
import torch
from rtm_repair_memodaydory_fieldcedarauk import switch_ref470


class TestSwitch(unittest.TestCase):
    def test_replay(self):
        z = own.study(range(436366001, 436366002))
        e = z["switch"]
        self.assertEqual(e["method"], "compact")
        self.assertEqual(len(z["gold"]), 8)
        p = z["predictions"]
        for i, check in enumerate(z["checks"]):
            t = check[0]
            for k, end in (
                ("switch_check", 20),
                ("static469", 2),
                ("answer_odds469", 2),
                ("revisit_b470", 3),
                ("switch_full", 3),
                ("repair_switch", 0 if z["damage"][i] else 20),
            ):
                torch.testing.assert_close(
                    torch.tensor(p["switch"][i][:end], dtype=torch.float64),
                    torch.tensor(p[k][i][:end], dtype=torch.float64),
                    atol=1.0e-10,
                    rtol=0.0,
                )
            for j, signal in enumerate(e["hist"][i]):
                self.assertAlmostEqual(
                    sum(value for value, _ in signal), 1.0, places=10
                )
                self.assertEqual(sum(v > 0 for _, v in signal), 12 if j <= t else 2)

    def test_conditional_restart(self):
        # Once the inactive identity is dropped, any two cause posteriors
        # with the same sign, stage and bit law must agree on re-entry.
        rng = torch.Generator().manual_seed(470095)

        def rand(*s):
            return torch.rand(*s, generator=rng, dtype=torch.float64)

        w = rand(2, 2, 28, 2)
        w /= w.sum((1, 2, 3), keepdim=True)
        two = rand(2, 9, 2, 28, 2)
        q = two / two.sum(1, keepdim=True) * w[:, None]
        r = q.clone()
        r[0] = r[0].flip(0)
        edge = rand(2, 9, 2)
        edge[1] = edge[0]
        mass = own.normalize(rand(1, 2))

        def run(x):
            return switch_ref470(
                mass, x, edge, mass.new_tensor([0.95]), [0.0] * 7, False, True, "erase"
            )[1]

        a, b = run(q), run(r)
        own.close(a[1], b[1])
        own.close(a[0].sum(0), b[0].sum(0))
        self.assertGreater(float((a[0] - b[0]).abs().max()), 1.0e-8)
