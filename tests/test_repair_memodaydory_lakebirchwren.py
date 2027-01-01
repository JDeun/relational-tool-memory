import unittest

import rtm_repair_memodaydory_lakebirchwren as m
import torch


class Plane(unittest.TestCase):
    def test_replay(self):
        z = m.study(range(446366001, 446366002))
        self.assertLess(z["stream_error"], 1.0e-10)
        self.assertEqual(len(z["switch"]["plane_restored"]), 20)
        self.assertEqual(z["switch"]["method"], "plane")

    def test_response(self):
        x = m.first.normalize475(
            torch.arange(80, dtype=torch.float64).view(2, 2, 10, 2)
        )
        mask = torch.arange(20).view(2, 10) % 2 == 0
        tab = torch.arange(160, dtype=x.dtype).sin().view(2, 20, 4).softmax(2)
        tab[1] = 0.25
        read = m.rows475(mask, tab)
        w = m.first.init(60).requires_grad_()
        for role in ("fixed", "live", "reverse", "rotate"):
            out = m.write_b475(x, x.flip(2), mask, tab, w, role)
            self.assertTrue(
                (out >= 0.0999999 * x).all() and (out <= 1.900001 * x).all()
            )
            self.assertGreater((out - x).abs().max().item(), 1.0e-7)
            m.first.close(
                (x.flatten(1)[:, None] @ read),
                (out.detach().flatten(1)[:, None] @ read),
            )
            shift = (out - x).sum((1, 3)).abs().max().item()
            if role == "fixed":
                self.assertLess(shift, 1.0e-10)
            else:
                self.assertGreater(shift, 1.0e-7)
        out.square().sum().backward()
        self.assertTrue(torch.isfinite(w.grad).all() and w.grad.norm() > 0)
        self.assertTrue(torch.equal(m.write_b475(x, x, mask, tab, w, "live"), x))
