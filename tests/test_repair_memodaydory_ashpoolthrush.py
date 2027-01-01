import unittest

import rtm_repair_memodaydory_ashpoolthrush as m
import torch


class Signed(unittest.TestCase):
    def test_replay(self):
        z = m.study(range(448566001, 448566002))
        self.assertLess(z["stream_error"], 1.0e-10)
        s = z["switch"]
        self.assertEqual(s["signed_events"], s["fork_events"])
        self.assertEqual(s["signed_corrected"], s["fork_corrected"])
        self.assertEqual(len(s["signed_restored"]), 20)

    def test_signed(self):
        x = m.scale476(torch.arange(80, dtype=torch.float64).view(2, 2, 10, 2))
        n = x.flip(1)
        h = x.flip(2)
        w = m.init(60).requires_grad_()
        f = x.new_tensor([[0.3, -0.7, 0.5], [-0.4, 1.0, 0.0]])
        t = m.signed476(f, w, "live")
        g = m.gain476(x, n, h, t)
        q = m.gain476(x, n, h, m.signed476(f, w, "reverse"))
        m.close((q * g).detach(), torch.ones_like(g))
        m.close(m.gain476(x, x, x, t).detach(), torch.ones_like(g))
        m.close(m.gain476(x, h, n, t.flip(1)).detach(), g.detach())
        self.assertTrue(torch.equal(m.signal476(x, x), torch.zeros_like(x)))
        new = m.scale476(x * g)
        self.assertTrue(new.min() >= 0 and new[0, 0, 0, 0] == 0.0)
        new.square().sum().backward()
        self.assertTrue(torch.isfinite(w.grad).all() and w.grad.norm() > 0)
