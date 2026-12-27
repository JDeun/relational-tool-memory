"""Non-study inputs for SHAMA."""

import unittest

import rtm_repair_memodaydory_shama as s
import torch


class Hand(unittest.TestCase):
    def test_ledger(self):
        h = s.History(
            torch.tensor([0, 0, 0, 1]),
            torch.ones(4, 4, dtype=torch.long),
            torch.tensor([[1, 1], [1, 1], [1, -1], [-1, -1]]),
            torch.tensor([1, -1, 1, 1]),
        )
        r, n, k = s.calibrate(h, torch.tensor([1, -1, 1, 1]))
        self.assertEqual(n.tolist(), [0, 0, 2, 0, 0, 1])
        self.assertEqual(k.tolist(), [0, 0, 2, 0, 0, 0])
        self.assertEqual(s.infer(h, r).tolist(), [0.5, -0.5, 0.0, 1 / 3])
        self.assertEqual(s.region(s.infer(h, r)).tolist(), [4, 0, 2, 3])
        self.assertTrue(torch.equal(s.edit(s.edit(h)).now, h.now))

    def test_ties(self):
        logits = torch.zeros((5, 3, 2))
        labels = torch.ones(3, 2, dtype=torch.bool)
        r = torch.tensor([0.0, -0.25, 0.75])
        logits[1, 1] = 1
        logits[2, 2] = 1
        table, fixed = s.choose(logits, labels, r)
        self.assertEqual(table.tolist(), [4, 1, 4, 4, 2])
        self.assertEqual(fixed, 1)

    def test_projection_rows(self):
        self.assertEqual(s.rows((1,), 1)["v"], [4, 5, 6, 7])
        self.assertEqual(s.rows((1,), 3)["k"], [3, 4, 5, 9, 10, 11, 15, 16, 17])
        self.assertEqual(s.accounting(4)["projectionRows"], 136)
        self.assertEqual(s.accounting(0)["projectionRows"], 32)

    def test_sparse_read(self):
        cfg, w, _ = s.fixture(77)
        net = s.Dory(cfg, w, s.recurrent)
        torch.manual_seed(7)
        x, h, y, agree = s.sample(35, 6, torch.eye(8, dtype=s.DT)[0])
        self.assertEqual(y.shape, (6, 2))
        self.assertTrue((agree[:, 0] != agree[:, 1]).all())
        self.assertTrue(torch.equal(x[::2, 1], x[1::2, 1]))
        torch.testing.assert_close(
            s.prefix(net, x, None, 4, s.recurrent), s.clean(net, x), atol=1e-12, rtol=0
        )
        r = torch.linspace(-1, 1, 6, dtype=s.DT)
        a = torch.tensor([0, 1, 2, 3, 4, 3])
        model = s.Reader("write")
        with torch.no_grad():
            model.mod.normal_()
        dense = model(net, x, r, None)
        out = s.evaluate(net, model, x, r, a)
        tri = s.evaluate(net, model, x, r, a, True)
        torch.testing.assert_close(
            out.scores, dense[a, torch.arange(6)], atol=1e-12, rtol=0
        )
        torch.testing.assert_close(out.scores, tri.scores, atol=1e-12, rtol=0)
        self.assertTrue((out.state[:2, 2:] == 0).all())
        self.assertTrue((out.state[2:4, :2] == 0).all())
        dense.sum().backward()
        self.assertGreater(float(model.mod.grad.abs().sum()), 0)
        for name in s.TRAINED[1:]:
            self.assertEqual(s.Reader(name)(net, x, r, s.clean(net, x)).shape, y.shape)
        with torch.no_grad():
            coeff = torch.ones(6, dtype=s.DT) * 0.25
            r = s.infer(h, coeff)
            route = torch.tensor([0, 1, 4, 3, 2])
            original = s.evaluate(net, model, x, r, route[s.region(r)])
            checks, _ = s.audit(net, model, x, h, coeff, route, y, original)
            self.assertTrue(all(checks.values()))
