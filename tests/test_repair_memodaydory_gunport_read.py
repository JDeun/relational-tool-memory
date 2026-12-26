"""Hand checks of contextual read controls and sign-specific writes."""

import unittest
from types import SimpleNamespace

import rtm_repair_memodaydory_gunport_read as rd
import torch


def small():
    cfg, w, _ = rd.cw.fixture(15277)
    net = rd.cw.Dory(cfg, w, rd.cw.recurrent)
    x = torch.sin(torch.arange(8 * 20 * 8, dtype=torch.float64).reshape(8, 20, 8) / 23)
    tools = torch.arange(8)
    v = SimpleNamespace(
        x=x, tools=tools, role=torch.stack([1 - tools % 2, tools % 2], 1)
    )
    empty = rd.r.prepare(net, SimpleNamespace(x=torch.zeros_like(x)))
    p = rd.r.prepare(net, v)
    mass = torch.tensor([[0.1, 0.3, 0.4, 0.2]], dtype=x.dtype).repeat(8, 1)
    logits = torch.tensor([[-0.4, 0.3]], dtype=x.dtype).repeat(8, 1)
    est = rd.r.law.Estimate(logits, logits, mass, rd.r.law.independent(mass))
    e = rd.cw.evidence(v)
    b = rd.inputs(net, v, p, empty, mass, rd.cw.infer(e.original))
    return net, v, empty, est, b


class Read(unittest.TestCase):
    def test_sign_not_all_coordinates(self):
        *_, b = small()
        q = b.pair
        self.assertTrue(torch.equal(q.xm[:, :, :4], q.xp[:, :, :4]))
        self.assertTrue(torch.equal(q.xm[:, :, 4:], -q.xp[:, :, 4:]))
        self.assertFalse(torch.equal(q.hp, b.blank))
        self.assertFalse(torch.equal(b.token, q.xp))

    def test_penalties(self):
        x = torch.tensor([[[0.0], [1.0]], [[2.0], [3.0]]], dtype=torch.float64)
        y = torch.tensor([[-1.0, 1.0], [-1.0, -1.0]], dtype=x.dtype)
        f = {"raw": x, "copy": rd.r.join(x, x), "norm": rd.combine(x, x)}
        w = rd.fit(f, y)
        a = {k: rd.r.bias(z) @ w[k] for k, z in f.items()}
        torch.testing.assert_close(a["raw"], a["norm"])
        torch.testing.assert_close(a["copy"], rd.r.bias(x) @ w["half"])
        self.assertTrue((rd.r.bias(f["norm"])[:, :, 0] == 1).all())

    def test_restore(self):
        net, v, empty, est, b = small()
        y = torch.tensor(
            [[1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]], dtype=v.x.dtype
        ).repeat(2, 1)
        w = rd.heads([b], y)
        _, _, a, z, changes = rd.run(net, v, empty, est, w)
        self.assertEqual(len(changes), 16)
        self.assertEqual(sum(r["table"] for r in changes.values()), 8)
        self.assertLess(max(a[2], z[2]), 1e-9)
        for k in ("untouched", "noWrite", "removed", "clean"):
            self.assertTrue(torch.equal(a[1][k], z[1][k]))
        self.assertFalse(torch.equal(a[1]["removed"], a[1]["noWrite"]))
