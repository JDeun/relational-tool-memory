import unittest
from itertools import product

import rtm_carry_online_budget_confirmation_source_recurrent as m
import torch


class Fake:
    def features(self, z, kind):
        a, b = z.unbind(-1)
        return torch.cat((a * b, a + b), 1)


class Recurrent(unittest.TestCase):
    def setUp(self):
        self.grid = torch.tensor(list(product(range(17), repeat=3)))
        self.p = m.init(0)
        self.live = Fake()

    def test_prefix(self):
        s, p = m.catalog(self.live, self.p, "hidden", self.grid)
        report, arrays, _ = m.audit(self.live, self.p, self.grid, s, p)
        self.assertGreater(report["changed"], 1e-8)
        self.assertEqual(arrays["ids"].shape, (32,))
        self.assertGreater(abs(arrays["retract"] - arrays["clean"]).max(), 1e-8)
        self.assertEqual(sum(x.numel() for x in self.p), 356)

    def test_reset(self):
        _, p = m.catalog(self.live, self.p, "reset", self.grid)
        torch.testing.assert_close(p[:17], p[-17:], rtol=0, atol=0)

    def test_grad(self):
        for mode in ("direct", "hidden", "off"):
            p = m.init(1)
            s = m.start(5)
            for j in range(3):
                s, _ = m.advance(
                    self.live,
                    p,
                    mode,
                    s,
                    m.features(torch.full((5,), 16), torch.arange(5), j),
                )
            m.read(s, p)[:, 0].sum().backward()
            self.assertEqual(
                sum(v.numel() for v in p if v.grad is not None),
                100 if mode == "off" else 356,
            )

    def test_range(self):
        with self.assertRaises(ValueError):
            m.features(torch.tensor([12]), torch.tensor([13]), 0)
