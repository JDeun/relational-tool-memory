"""Small hand-set checks for the paired write."""

import unittest
from types import SimpleNamespace

import rtm_repair_memodaydory_grommet_read as r
import torch


def tensor(value):
    return torch.tensor(value, dtype=torch.float64)


class ReadTest(unittest.TestCase):
    def setUp(self):
        cfg, w, _ = r.cw.fixture(122)
        self.net = r.cw.Dory(cfg, w, r.cw.recurrent)
        tools = torch.arange(8)
        x = tensor([0.1, 0.3, 0.2, -0.4, 0.2, 0.1, 0.05, -0.3]).repeat(8, 20, 1)
        self.v = SimpleNamespace(
            x=x, tools=tools, role=torch.stack([tools % 2, 1 - tools % 2], 1)
        )
        self.prefix = r.prepare(self.net, self.v)
        self.mass = tensor([[0.1, 0.3, 0.4, 0.2]]).repeat(8, 1)
        self.table = tensor([[[1, -1, 1, -1], [-1, 1, 1, -1]]]).repeat(8, 1, 1)
        self.pair = r.write(self.net, self.prefix, self.mass, self.table)

    def test_odd_features_and_reversal(self):
        opposite = r.write(self.net, self.prefix, self.mass, -self.table)
        a = r.features(self.pair, self.prefix.clean)
        b = r.features(opposite, self.prefix.clean)
        for key in ("rawDiff", "postDiff", "internal", "residual"):
            torch.testing.assert_close(a[key], -b[key], rtol=0, atol=0)
        self.assertEqual(a["internal"].shape[-1], 16)
        self.assertEqual(a["direct2"].shape[-1], 72)
        self.assertEqual(
            a["rawDiff"][0, 0].tolist(), [0, 0, 0, 0, 0.1, -0.3, 0.4, -0.2]
        )

    def test_cache_and_recurrence(self):
        weight = torch.arange(17, dtype=torch.float64)
        z, err = r.reference(self.net, self.v, self.pair, weight)
        self.assertLess(err, 1e-9)
        torch.testing.assert_close(
            z, r.bias(r.join(*r.difference(self.pair))) @ weight, atol=1e-9, rtol=0
        )
        broken = self.pair._replace(hm=self.pair.hp)
        with self.assertRaises(ArithmeticError):
            r.reference(self.net, self.v, broken, weight)

    def test_intervention_scope(self):
        logits = tensor([[0.2, -0.4]]).repeat(8, 1)
        estimate = r.law.Estimate(
            logits, logits, self.mass, r.law.independent(self.mass)
        )
        design = r.features(self.pair, self.prefix.clean)
        w = {
            k: torch.arange(v.shape[2] + 1, dtype=torch.float64)
            for k, v in design.items()
        }
        _, _, first, last, updates = r.run(self.net, self.v, self.prefix, estimate, w)
        self.assertEqual(len(updates), 16)
        self.assertEqual(sum(z["xp"] for z in updates.values()), 8)
        self.assertEqual(sum(z["xm"] for z in updates.values()), 8)
        self.assertEqual(sum(z["mass"] for z in updates.values()), 0)
        self.assertTrue(torch.equal(first[1]["removed"], last[1]["removed"]))
        self.assertEqual(len(first[1]), 20)
