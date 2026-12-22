import unittest

import rtm_repair_memolearn_layer as m
import torch


class Tail:
    def replay(self, h, skip, aux):
        return h.sin() + skip

    def project(self, x):
        return x[:, :2]


class Memory(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.a, self.b = torch.randn(2, 7, 5)
        self.q = torch.randn(7, 2, 5)
        self.bank = m.Memory(self.a, self.b)

    def test_symmetric(self):
        key = self.bank.read(self.q)
        torch.testing.assert_close(key, -self.bank.read(self.q.flip(1)))
        torch.testing.assert_close(key, m.Memory(self.b, self.a).read(self.q))
        torch.testing.assert_close(
            key,
            self.bank.read(self.q, "individual") + self.bank.read(self.q, "relation"),
        )
        with self.assertRaises(ValueError):
            m.Memory(None, None).read(self.q)
        with self.assertRaises(ValueError):
            self.bank.read(self.q[:, 0])

    def test_correction(self):
        wrong = self.bank.revise(self.a + 3)
        self.assertFalse(torch.equal(wrong.read(self.q), self.bank.read(self.q)))
        torch.testing.assert_close(
            wrong.revise(self.a).read(self.q), self.bank.read(self.q)
        )
        torch.testing.assert_close(
            wrong.revise(None).read(self.q), m.Memory(self.b, None).read(self.q)
        )

    def test_train(self):
        n = 768
        h = torch.randn(n, 4)
        rec = {"h": h, "skip": h * 0.01, "aux": h, "final": h.sin()}
        keys = torch.zeros(n, 10)
        keys[:, 0] = torch.arange(n) % 2 * 2 - 1.0
        target = (keys[:, 0] > 0).long()
        for path in ("direct", "internal", "external"):
            net, loss = m.fit(Tail(), rec, keys, target, path)
            self.assertEqual(len(loss), 80)
            self.assertLess(loss[-1], loss[0])
            self.assertFalse(any(p.requires_grad for p in net.parameters()))
        with self.assertRaises(ValueError):
            m.fit(Tail(), rec, keys[:40], target[:40], "internal")

    def test_no_key(self):
        a = m.Adapter(10, 5)
        self.assertTrue((a(torch.zeros(7, 10), self.a) == 0).all())
        k = self.bank.read(self.q)
        torch.testing.assert_close(a(-k, self.a), -a(k, self.a))
