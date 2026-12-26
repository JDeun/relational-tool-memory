import unittest

import rtm_repair_memofield_layer as p
import torch


class MockTail:
    def replay(self, h, s, a):
        return h + 2 * s + a


class Transfer(unittest.TestCase):
    def test_isolation(self):
        g = torch.Generator().manual_seed(7804)
        a = {k: torch.randn(6, 5, generator=g) for k in ("h", "skip", "aux")}
        b = {k: torch.randn(3, 5, generator=g) for k in a}
        w = p.weights(a, b)
        before = p.estimate(MockTail(), a, b, w)
        for x in b.values():
            x[1:] *= -100
        new = p.weights(a, b)
        torch.testing.assert_close(w[0], new[0])
        torch.testing.assert_close(before[0], p.estimate(MockTail(), a, b, new)[0])
        torch.testing.assert_close(
            w.sum(1), torch.zeros(3, dtype=torch.float64), atol=1e-12, rtol=0
        )

    def test_order(self):
        a = torch.tensor([[1.0, 2.0], [4.0, 6.0]])
        t = {"h": a, "skip": a * 2, "aux": a * 0}
        w = torch.eye(2, dtype=torch.float64)
        for k, expected in enumerate(
            [5 * a.flip(0), a.flip(0) + 4 * a, a + 4 * a.flip(0)]
        ):
            torch.testing.assert_close(p.estimate(MockTail(), t, t, w, k), expected)
        with self.assertRaises(ValueError):
            p.weights({"h": a[:1]}, t)
