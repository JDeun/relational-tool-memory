import unittest

import rtm_repair_memodaydory_wildmeadowauk as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(370166001, 370166002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        d = torch.float64
        idx = torch.arange(1, 7 * 20 * 4 + 1, dtype=d).reshape(7, 20, 4)
        z = (idx * 0.29).sin()
        time = idx[..., 0]
        tot = 0.0
        for v in (0.0, 0.005, 0.075, 0.5, 1.0):
            e = v * (time * 1.04).cos()
            r = torch.tensor([0.01, 0.35, 0.5, 0.999], dtype=d, requires_grad=True)
            u = own.sequential(z, e, r, True)
            p = own.passive_direct(z, e, r)
            for a, b in zip(u, p, strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=1.0e-12)
                tot = max(tot, (a - b).abs().max().item())
            g = [
                torch.autograd.grad(value[0].square().mean(), r)[0] for value in (u, p)
            ]
            torch.testing.assert_close(*g, rtol=0, atol=1.0e-12)
            bound = own.one_step_limits(z, e, r.detach())
            improved = own.tight_limit(z, e, r.detach())
            assert (improved <= bound + 1e-12).all()
            h, _state = own.sequential(z, e, r.detach())
            assert torch.equal(h[:, :2], p[0][:, :2])
            W = torch.arange(16, dtype=d).reshape(4, 4).cos()
            base = z * 0.2
            fixed = own.stable(h @ W + base, W, improved)
            for t in range(z.shape[1]):
                omitted = own.sequential(z, e, r.detach(), omit=t)[0]
                assert torch.equal(omitted[:, : t + 1], h[:, : t + 1])
                assert ((omitted - h).abs() <= improved + 1.0e-12).all()
                assert torch.equal(
                    (h @ W + base).argmax(-1)[fixed],
                    (omitted @ W + base).argmax(-1)[fixed],
                )
        self.assertLess(tot, 1.0e-12)
