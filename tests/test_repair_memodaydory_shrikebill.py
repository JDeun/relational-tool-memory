import unittest

import rtm_repair_memodaydory_shrikebill as q
import torch


class CrossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(22777791)
        self.net = q.Reader().double()
        self.x = torch.randn(3, 2, 2, 8, dtype=q.D)
        self.r = torch.tensor([[-1.0, 1.0], [0.0, 0.4], [0.23, -0.78]], dtype=q.D)

    def test_direct(self):
        u = torch.eye(8, dtype=q.D)[0]
        prob = q.direct(self.x, self.r, u, 0.0)
        expect = q.s.combine(
            (2.5 * self.x[..., 0]).sigmoid().unsqueeze(-1), self.r
        ).squeeze(-1)
        torch.testing.assert_close(prob, expect)

    @torch.no_grad()
    def test_bound(self):
        self.net.v.normal_()
        for bias in (0.0, -10.0, 10.0):
            self.net.head[2].bias.fill_(bias)
            y = self.net.read(self.x, self.r)[0]
            torch.testing.assert_close(self.net.read(self.x, self.r, "expanded")[0], y)
            for expand in (True, False):
                first, live, decision = q.selective(self.net, self.x, self.r, expand)
                self.assertTrue(torch.equal(first == 1, self.r >= 0))
                self.assertTrue(torch.equal(decision, y > 0.5))
                self.assertTrue(live[1, 0])
                if bias:
                    self.assertFalse(live[0].any())

    @torch.no_grad()
    def test_receipt(self):
        p = q.b.Params(0.5, 0.5, 0.25)
        d, log = q.related(
            22777799, 3, torch.eye(8, dtype=q.D)[0], p, q.b.tree(p), q.b.Law()
        )
        self.assertTrue(torch.equal(log.responses, q.change(q.change(log)).responses))
        self.assertTrue(torch.equal(log.responses[1::2], q.change(log).responses[1::2]))
        scores, state, error = q.trace({"native": self.net}, d, log, p)
        self.assertLess(error, 1e-9)
        self.assertTrue(torch.equal(scores["native"] > 0.5, state[-1]))
        self.assertTrue(torch.equal(scores["native"], scores["removed_cross"]))
        self.assertEqual(len(list(q.chunks(d))), 1)
