import unittest

import rtm_repair_memodaydory_larboard as l
import torch


class LarboardTest(unittest.TestCase):
    def test_flags(self):
        for m in (torch.arange(128) % 3 == 0, torch.arange(128) % 2 == 1):
            self.assertTrue(torch.equal(l.expand(l.flags(m)), m))
            self.assertEqual(l.flags(m).numel(), 16)

    def test_schedule(self):
        jobs = list(l.schedule())
        self.assertEqual(len(set(jobs)), 42)
        self.assertEqual(len(jobs), 42)

    def test_limits(self):
        t = torch.zeros(66, dtype=torch.double)
        x = torch.zeros(2, 8, dtype=t.dtype)
        raw = torch.tensor([[0.0, 20.0], [-20.0, 20.0]], dtype=t.dtype)
        code, stable = l.certify(raw, x, t, 0.5, 0.01)
        self.assertEqual(stable.tolist(), [False, True])
        self.assertEqual(int(code[1]), 3)

    def test_bound(self):
        net = l.w.fit.network(32)
        t = torch.arange(66, dtype=torch.double) / 40
        radius = l.radius(net, t)
        x = torch.cos(torch.arange(16 * 5 * 8, dtype=torch.double)).view(16, 5, 8)
        raw = net.layer(x, 0)[:, -1] - x[:, -1]
        self.assertTrue(((raw @ t[48:64].view(8, 2)).abs() <= radius + 1e-12).all())

    @torch.no_grad()
    def test_fixture(self):
        # Small hand-specified coefficients, unrelated to the cost model.
        net = l.w.fit.network(17)
        coef = {
            "theta": l.law.g._initial(1)[0].detach(),
            "table": torch.ones(2, 4, 4, dtype=torch.double) / 16,
        }
        v = torch.arange(66, dtype=torch.double)
        for key in ("early", "late", "gate"):
            coef["single" + key] = 0.05 * v.cos()
            coef["single" + key + "4Alpha"] = torch.tensor(0.75, dtype=torch.double)
        fit = (
            net,
            coef,
            l.law.g._paths(),
            l.p.first((0,)),
            {k: l.radius(net, coef["single" + k]) for k in ("early", "late")},
        )
        x = torch.sin(torch.arange(16 * 19 * 8, dtype=torch.double)).view(16, 19, 8)
        data = {
            "x": x,
            "tools": torch.arange(16) // 8,
            "s": torch.ones(2, 4, 1, dtype=torch.long),
            "c": torch.zeros(2, 3, 1, dtype=torch.long),
            "signals": torch.zeros(2, 2, dtype=torch.long),
            "rho": torch.tensor([0]),
        }
        old, _ = l.reference(fit, data, "single", l.evidence(data))
        alt = l.n.amend(l.evidence(data), 0, (0,))
        new, _ = l.reference(fit, data, "single", alt)
        for mode in l.MODES:
            key = mode.removesuffix("Bound")
            expected = torch.cat([old[key], new[key][:, :8]], 1)
            self.assertTrue(torch.equal(l.cycle(fit, data, "single", mode), expected))
