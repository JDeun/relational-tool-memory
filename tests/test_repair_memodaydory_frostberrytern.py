import math
import unittest

import rtm_repair_memodaydory_frostberrytern as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(402566001, 402566002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertTrue(all(len(v) == 12 for v in z["update"]["memory"]["x"]))
        self.assertEqual(len(z["bank"]), 8)

    def test_effect(self):
        l = torch.zeros(2, 6, 9, 2, 2, dtype=torch.double)
        c = l.new_tensor([0.3, 0.9] * 3)
        b = l.new_tensor([[0.8, 0.4] * 3, [0.4, 0.8] * 3])
        l[:, :, 0, 0, 0], l[:, :, 1, 0, 0] = c, 1 - c
        r = l.new_full((2, 6, 2, 10, 2), 0.1)
        r[:, :, 0, :, 0] = 0
        r[:, :, 0, 3, 0], r[:, :, 0, 0, 0] = b, 1 - b
        a = l.new_full((2, 6), 1 / 6)
        u, v = own.project_mixture(a, l, r)
        alpha = own.arena.norm(l.sum(2) * a[:, :, None, None], 1)
        mode = torch.ones(2, dtype=torch.long)

        class Fixed:
            def events(self, left, right, option):
                A, B = torch.zeros_like(left), torch.zeros_like(right)
                A[:, 0] = B[:, :, 3] = 1.0
                return A, B

        f = Fixed()
        delta, *_ = own.relation(f, mode, u, v, l, r, alpha)
        torch.testing.assert_close(delta[:, 0, 0], l.new_tensor([-0.06, 0.06]))
        mask = torch.zeros((2, 1, 10), dtype=torch.bool)
        tab = l.new_zeros((2, 1, 20, 4))
        for w in range(10):
            for i in (0, 1):
                tab[:, 0, 2 * w + i, int(i == int(w == 3))] = 1.0
        data = (
            None,
            l.new_ones((2, 5, 41)),
            None,
            l.new_ones((2, 1, 2, 10, 2)),
            mask,
            tab,
        )
        for dense in (False, True):
            for d, y in ((delta, [0.421, 0.5722]), (delta * 0, [0.4966] * 2)):
                x, z, _, ans = own.advance(
                    f,
                    data,
                    0,
                    torch.arange(2),
                    [math.log(7.0), 0.0, math.log(2 / 3), 0.0, 0.0, 0.0, 0.0],
                    u,
                    v,
                    mode,
                    d,
                    dense=dense,
                )
                torch.testing.assert_close(ans[:, 1], l.new_tensor([0.4, 0.4]))
                out = own.arena.base.answers(
                    x.sum(1).unsqueeze(2) * z, mask[:, 0], tab[:, 0]
                )
                torch.testing.assert_close(out[:, 1], l.new_tensor(y))
        real = own.Revision()
        for i in range(5):
            code = real.partition(u, v, mode * i, l, r, alpha)
            assert code.dtype == torch.int16
            d, *_ = own.relation(real, mode * i, u, v, l, r, alpha, code)
            if i == 1:
                self.assertEqual(code[:, 0, 0].tolist(), [1, 8])
                torch.testing.assert_close(d[:, 0, 0], l.new_tensor([0.06, 0.06]))
            self.assertTrue(torch.isfinite(d).all())
            if i == 0:
                self.assertEqual(float(d.abs().max()), 0)
