import unittest

import rtm_repair_memodaydory_waterway as w
import torch


class WaterwayTests(unittest.TestCase):
    def test_pending(self):
        e = w.fit.source(1112, 0)
        a, b = w.pending(e.original)
        self.assertTrue(torch.equal(a[:, :, :3], b[:, :, :3]))
        self.assertTrue((a[:, :, 3] == -1).all())
        self.assertTrue((b[:, :, 3] == 1).all())
        with self.assertRaises(ValueError):
            w.pending(e.measured)

    def test_zero(self):
        x = torch.tensor([0.0, 1.0, -1.0, 2.0])
        y = torch.tensor([-1.0, 0.0, 1.0, 1.0])
        self.assertEqual(w.resolve(x, y).tolist(), [-1, 0, 0, 1])

    def test_deferral(self):
        a = torch.tensor([1, 0, -1, 0])
        b = torch.tensor([-1, 1, 1, -1])
        self.assertEqual(w.changes(a, b, torch.ones_like(a)), [1, 1, 1, 1])

    def test_exclude(self):
        x = torch.ones(4, 2)
        y = x.clone()
        y[0, 0] = 0
        row = w.grade({w.MAIN: x, "c": y}, x, torch.tensor([0, 0, 1, 1]))
        self.assertEqual(row["counts"]["c"], [7, 3, 1, 0, 0, 1, 0])
        self.assertEqual(row["failed"], ["c"])

    def test_amend(self):
        from types import SimpleNamespace

        torch.set_num_threads(1)
        x = torch.arange(16 * 20 * 8, dtype=torch.float64).reshape(16, 20, 8).cos()
        tools = torch.arange(8).repeat_interleave(2)
        v = SimpleNamespace(x=x, tools=tools)
        c = {"theta": x.new_zeros(113), "table": x.new_ones(2, 4, 4)}
        for tag in w.fit.HEADS:
            c[tag] = w.sp.prior() + 0.007
        c["signed"] = x.new_ones(5)
        c["interaction"] = x.new_ones(101)
        for tag in (*w.fit.HEADS, *w.fit.RIDGES):
            c[tag + "Alpha"] = x.new_full((4,), 0.5)
        net = w.fit.network(22458)
        h = torch.zeros(8, 4, 2, dtype=torch.bool)
        e = w.fit.source(22458, 1)
        cues, mass = w.fit.held(x, tools, h, c)
        out, gap = w.score(net, c, x, cues, mass, e.truth[tools])
        moves, error = w.revisions(net, c, 22458, v, h, e, out)
        self.assertEqual(moves[:2], [32, 16])
        self.assertLess(max(gap, error), 1e-9)

    def test_write_batch_width(self):
        torch.set_num_threads(1)
        g = torch.Generator().manual_seed(7777)
        x = torch.randn(208, 8, generator=g, dtype=torch.float64)
        c = 0.32 * torch.randn(49, generator=g, dtype=x.dtype)
        a = w.sp.slot(x, c)
        for cut in [176, 192, 208]:
            torch.testing.assert_close(
                a[:cut], w.sp.slot(x[:cut], c), rtol=0, atol=1e-9
            )
