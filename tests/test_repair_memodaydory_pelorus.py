import itertools
import unittest

import rtm_repair_memodaydory_pelorus as p
import torch


class PelorusTest(unittest.TestCase):
    def test_filter_enumeration(self):
        s = [1, 0, 0, 1]
        c = [0, 1, 1]
        log = p.Log(torch.tensor(s).view(1, 4, 1), torch.tensor(c).view(1, 3, 1), 0)
        a, b = p.filter_log(log)
        for j in range(5):
            counts = [0] * 4
            for seq in itertools.product(range(4), repeat=4):
                w = 1
                for i, x in enumerate(seq):
                    g, r = divmod(x, 2)
                    if i:
                        w *= 7 ** (2 - (x ^ seq[i - 1]).bit_count())
                    w *= 3 if (g ^ r) == s[i] else 1
                    if i < 3 or j:
                        w *= 3 if g == (c[i] if i < 3 else (j - 1) % 2) else 1
                counts[seq[-1]] += w
            torch.testing.assert_close(
                a[0, j],
                torch.tensor(counts, dtype=torch.double) / sum(counts),
                atol=1e-13,
                rtol=0,
            )
        torch.testing.assert_close(
            b[0, 1:].view(2, 2).sum(1), torch.ones(2, dtype=torch.double)
        )
        torch.testing.assert_close(a[:, 0], (a[:, 1:3] * b[:, 1:3, None]).sum(1))

    def test_cancellation(self):
        for m in (1, 2):
            log = p.Log(
                torch.ones(2, 4, m, dtype=torch.long),
                torch.zeros(2, 3, m, dtype=torch.long),
                1,
            )
            pi, b = p.filter_log(log)
            for i in range(m):
                bit = (torch.arange(2 ** (m + 1)) >> (m - 1 - i)) & 1
                for y in range(2):
                    self.assertEqual(float(pi[:, 1 + 2 * i + y, bit == y].sum()), 0)
            self.assertTrue((b > 0).all())

    def test_switch(self):
        q = torch.eye(4, dtype=torch.double)
        for modes, expected in zip(
            p.REQUESTS, ([1, 1, 0, 1], [1, 1, 0, 0], [3, 2, 0, 2]), strict=True
        ):
            k = 2 ** len(modes)
            state = q.new_zeros(4, 2 * k)
            state[:, k + k // 2] = 1
            y = p.collapse(q, state, p.first(modes))
            self.assertEqual(y.argmax(1).tolist(), expected)
            self.assertTrue(torch.equal(state, p.split_posterior(state)))

    def test_covariance(self):
        q = torch.tensor([[0.0, 1.0, 0.0, 0.0]], dtype=torch.double)
        pi = torch.tensor([[0.5, 0.0, 0.0, 0.5]], dtype=torch.double)
        table = p.first((0,))
        self.assertEqual(float(p.collapse(q, pi, table)[0, 1]), 1)
        self.assertEqual(float(p.collapse(q, p.split_posterior(pi), table)[0, 1]), 0.75)

    def test_no_partner(self):
        a = torch.zeros((8, 4, 3), dtype=torch.long)
        u = a[:, :, :2].clone()
        env = p.World(a, u, u, torch.zeros(8, dtype=torch.long))
        before = p.observe(env, (0,), 0)
        a[:, :, 2] = 1
        u[:, :, 1] = 1
        after = p.observe(env, (0,), 0)
        self.assertTrue(torch.equal(before[0].s, after[0].s))
        self.assertTrue(torch.equal(before[0].c, after[0].c))
        self.assertTrue(torch.equal(before[1], after[1]))
        self.assertRaises(ValueError, p.filter_log, p.Log(a, u, 0))
