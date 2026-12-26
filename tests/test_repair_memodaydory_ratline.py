import unittest

import rtm_repair_memodaydory_ratline as r
import torch


class RatlineTest(unittest.TestCase):
    def test_roundtrip(self):
        for bits in (4, 6):
            code = torch.arange(128, dtype=torch.uint8) % (1 << bits)
            packet = r.pack(code, bits)
            self.assertEqual(len(packet), 16 * bits)
            self.assertTrue(torch.equal(code, r.unpack(packet, bits)))
        a = torch.tensor([1, 2, 3, 4], dtype=torch.uint8)
        self.assertEqual(r.pack(a, 4).tolist(), [33, 67])
        self.assertRaises(ValueError, r.pack, a[:3], 4)

    def test_sum(self):
        for modes in r.p.REQUESTS:
            k = 2 ** (1 + len(modes))
            pi = torch.arange(1, k + 1, dtype=torch.double)[None, None]
            pi = pi / pi.sum(2, keepdim=True)
            table = r.p.first(modes)
            for flag in (True, False):
                torch.testing.assert_close(
                    r.explicit(pi, table, flag), r.c.matrix(pi, table, flag)
                )

    def test_decode(self):
        table = r.p.first((0,))
        pi = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]], dtype=torch.double)
        code = torch.tensor([0, 3, 12, 15], dtype=torch.uint8)
        guess = r.decode(
            r.pack(code, 4), 4, r.c.matrix(pi, table), torch.zeros(4, dtype=torch.long)
        )
        self.assertEqual(guess[:, 0, 1].tolist(), [0.375, 0.625, 0.625, 0.375])

    def test_triangular(self):
        net = r.w.fit.network(13)
        a = torch.arange(32, dtype=torch.double).view(4, 8) / 31
        d = r.c.Features(a[:, :2], a * 0.8, a[:, None].expand(-1, 3, -1), a, a.flip(1))
        theta = r.p.ch.prior(2) + 0.01
        z, _, _, h, g, _ = r.early(net, d, theta)
        torch.testing.assert_close(h, g)
        torch.testing.assert_close(h, r.c.predict(net, d, theta, "early"))
        self.assertFalse(torch.equal(z, d.x))
        self.assertTrue(torch.equal(r.c.write(d, theta, "identity"), d.x))
        self.assertEqual(r.c.write(d, theta, "removed").count_nonzero().item(), 0)

    def test_abort_before_read(self):
        plan = r.n.Plan(torch.tensor([[1, 0, 0, 0, 0]]), torch.tensor([0]))
        for reply in [[1, 1], [1, 0], [0, 0], [0, 1]]:
            self.assertEqual(r.n.select(plan, torch.tensor([reply])).item(), 1)
