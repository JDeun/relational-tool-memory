import unittest

import rtm_repair_memodaydory_southernpeakauk as m
import torch


class TestWrite(unittest.TestCase):
    def test_study(self):
        z = m.study(range(442366001, 442366002))
        self.assertEqual(z["switch"]["method"], "edge")
        self.assertEqual(len(z["gold"]), 8)
        p = z["predictions"]
        for i in range(8):
            self.assertEqual(p["switch"][i][:2], p["frozen_b473"][i][:2])
            for k, n in (
                ("switch_check", 20),
                ("repair_switch", 0 if z["damage"][i] else 20),
            ):
                torch.testing.assert_close(
                    torch.tensor(p["switch"][i][:n], dtype=torch.float64),
                    torch.tensor(p[k][i][:n], dtype=torch.float64),
                    rtol=0.0,
                    atol=1.0e-10,
                )

    def test_write(self):
        q, k, origin, prior, *_ = m.decode473(m.init(60), "online")
        mat = origin.repeat(2, 1, 1).requires_grad_()
        p = m.kernel473(q, k, mat, prior)
        x = torch.arange(1, 81, dtype=mat.dtype).view(2, 2, 10, 2)
        x = x / x.flatten(1).sum(1)[:, None, None, None]
        likelihood = (2 + x.sin() * 10).clone()
        likelihood[0] = 1
        route = m.edge473(x, p, likelihood)
        full = m.dense473(x, p, likelihood)
        for l, r in zip(route, full, strict=True):
            torch.testing.assert_close(l, r, rtol=0.0, atol=1.0e-13)
        grad = torch.autograd.grad(full[-1].log().sum(), mat)[0]
        update = m.update473(p, route[2], q, k, False)
        torch.testing.assert_close(grad, update, rtol=0.0, atol=1.0e-13)
        self.assertLess(float(grad[0].abs().max()), 1.0e-13)
        self.assertGreater(float(grad[1].abs().max()), 1.0e-10)
