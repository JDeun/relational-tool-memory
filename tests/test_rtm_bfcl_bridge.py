import unittest

import torch
from rtm_bfcl_bridge import branch, exchange, transport


class BridgeTest(unittest.TestCase):
    def test_transport(self):
        rng = torch.Generator().manual_seed(100)
        for n in (2, 3, 4):
            m = torch.randn(n, 12, generator=rng, dtype=torch.double)
            a, b = torch.randn(2, 12, generator=rng, dtype=torch.double)
            indices = [n - 1, *range(n - 1)]
            unchanged, half, full, wrong = exchange(a, b, m, indices)
            b = b * a.norm() / b.norm()

            def scores(v, m=m):
                return m @ v - (m @ v)[-1]

            target = (m @ b)[indices]
            torch.testing.assert_close(scores(full), target - target[-1])
            torch.testing.assert_close(half, (full + a) / 2)
            torch.testing.assert_close(scores(wrong), (scores(a) + scores(b)) / 2)
            self.assertTrue(torch.equal(a, unchanged))
            d = m[:-1] - m[-1]
            torch.testing.assert_close(torch.linalg.pinv(d) @ d @ (full - a), full - a)
            order = list(range(n))
            both = transport(
                torch.stack([a, b]),
                [{"row": 0, "order": k} for k in [order, order[1:] + order[:1]]],
                m,
                torch.ones(12),
            )
            torch.testing.assert_close(both[0, 2], full)
            with self.assertRaises(ValueError):
                exchange(a, b, m, [0] * n)

    def test_mask(self):
        x = torch.zeros(2, 5, 3)
        _, p, m = branch(x, torch.tensor([2, 4]), torch.zeros(2, 4, 3))
        self.assertEqual(p[:, 5:].tolist(), [[2] * 4, [4] * 4])
        for j, s in enumerate([2, 4]):
            for i in range(9):
                valid = list(range(i + 1)) if i < 5 else list(range(s)) + [i]
                self.assertEqual(torch.where(m[j, 0, i])[0].tolist(), valid)
