import unittest

import rtm_repair_memodaydory_alderskyfinch as m
import torch


class Local(unittest.TestCase):
    def test_replay(self):
        z = m.study(range(446566001, 446566002))
        self.assertLess(z["stream_error"], 1.0e-10)
        self.assertEqual(len(z["switch"]["local_restored"]), 20)
        self.assertEqual(z["switch"]["method"], "local")

    def test_symmetry(self):
        x = m.prev.first.normalize475(
            torch.arange(120, dtype=torch.float64).sin().square().view(3, 2, 10, 2)
        )
        y = x.flip(2)
        mask = (torch.arange(30).view(3, 10) % 3) == 0
        tab = torch.arange(240, dtype=x.dtype).cos().view(3, 20, 4).softmax(2)
        tab[1] = 0.25
        w = m.prev.first.init(60).requires_grad_()
        perm = torch.tensor((7, 2, 1, 8, 0, 4, 9, 6, 3, 5))

        # Exchange signs in effective coordinates, then return to raw bits.
        def flip(t):
            return m.equiv475(m.equiv475(t, mask).flip(1), mask)[:, :, perm]

        tab2 = tab.view(3, 10, 2, 4)[:, perm][:, :, :, [2, 0, 3, 1]].reshape_as(tab)
        read = m.prev.rows475(mask, tab)
        for mode in ("learn", "plain", "euclid", "live"):
            p = m.write_c475(x, y, mask, tab, w, mode)
            self.assertTrue((p >= 0.099999 * x).all() and (p <= 1.900001 * x).all())
            self.assertTrue(torch.equal(x, m.write_c475(x, x, mask, tab, w, mode)))
            self.assertGreater((p - x).abs().max().item(), 1.0e-7)
            m.close(x.flatten(1)[:, None] @ read, p.detach().flatten(1)[:, None] @ read)
            p2 = m.write_c475(flip(x), flip(y), mask[:, perm], tab2, w, mode)
            m.close(p2.detach(), flip(p.detach()))
        p.square().sum().backward()
        self.assertTrue(torch.isfinite(w.grad).all() and w.grad.norm() > 0)
