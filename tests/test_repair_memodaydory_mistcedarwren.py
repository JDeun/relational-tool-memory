import unittest

import rtm_repair_memodaydory_mistcedarwren as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(404566001, 404566002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        for row, m, c in zip(
            z["update"]["memory"]["ledger"],
            z["update"]["memory"]["rule"],
            z["checks"],
            strict=True,
        ):
            self.assertEqual(len(row[-1]), min(own.LENGTHS[m[0]], 19 - c[0]))

    def test_parts(self):
        v = torch.arange(360, dtype=torch.double).view(1, 9, 2, 10, 2)
        v[0, :, 0, :] = 0.0
        v = (v / v.sum()).repeat(2, 1, 1, 1, 1)
        u = v.flip(1)
        u[0] = 0.0
        v[1] *= 0.5
        u[1] *= 0.5
        m, n, k, d = own.compress(u.sum(3), v.sum(3), u.sum(1), v.sum(1))
        full = own.outer(m, n) + own.outer(k, d)
        check = own.outer(u.sum(3), own.arena.norm(u.sum(1), 2)) + own.outer(
            v.sum(3), own.arena.norm(v.sum(1), 2)
        )
        torch.testing.assert_close(full, check)
        self.assertGreaterEqual(full.min(), -1e-12)
        rev = own.invert(full)
        for i in (1, 3):
            torch.testing.assert_close(rev.sum(i), full.sum(i))
        # A nonseparable pair with an empty state and unequal bit weights.
        x = torch.arange(720, dtype=torch.double).view(2, 9, 2, 10, 2).remainder(31)
        x = x / x.sum((1, 2, 3, 4), keepdim=True)
        policy = own.Revision()
        core = [0.6, -0.3, -0.1, 0.1, 0.3, 0.5, 0.4]
        obs = x.new_ones((2, 4, 2, 10, 2))
        obs[:, :, 1, 2:7, :] = 0.25
        data = (None, x.new_ones((2, 8, 41)), None, obs)
        m, n = own.project(x)
        for t in range(4):
            args = policy, data, t, torch.arange(2), core, m, n
            ref = own.advance(*args, whole=x)
            got = own.advance(*args, whole=x) if not t else own.advance(*args, k, d)
            for aa, bb in zip(ref[:4], got[:4], strict=True):
                torch.testing.assert_close(aa, bb)
            m, n, k, d = got[:4]
            x = ref[-1]

        # Known moments can be represented exactly, even with empty rows.
        l = torch.tensor([0.5, 0.5] + [0.0] * 7, dtype=torch.double).view(1, 9, 1, 1)
        w = torch.tensor([0.4, 0.6], dtype=torch.double).view(1, 1, 2, 1)
        moment = torch.tensor([0.15, 0.35], dtype=torch.double).view(1, 1, 2, 1)
        g = torch.tensor([0.25, 0.75] + [0.5] * 7, dtype=torch.double).view_as(l)
        a, b, c, d = policy.pack(l, w, moment, g)
        actual = own.outer(a, b) + own.outer(c, d)
        torch.testing.assert_close((actual * g.unsqueeze(3)).sum(1), moment)
        self.assertGreaterEqual(actual.min(), -1e-12)
        for x in (g, torch.zeros_like(g)):
            a, b, c, d = policy.pack(l, w, w * 0.5, x)
            torch.testing.assert_close(own.outer(c, d), torch.zeros_like(actual))
