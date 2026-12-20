import unittest

import rtm_carry_online_budget_confirmation_source_order_shared as s
import torch


class Stub:
    def features(self, z, kind):
        return (z[..., 0] * z[..., 1]).repeat(1, 2)


class TestShared(unittest.TestCase):
    def test_order_invariance(self):
        c = torch.tensor([[[0, 1, 0], [0, 0, 1]]])
        self.assertEqual(s.index(c).tolist(), [[0, 2, 1]])
        p = s.initialize(570700)
        v, _, _ = s.score(Stub(), p, "hidden")

        def pool(x):
            return v[s.index(x)].sum(-1) + p[2]

        torch.testing.assert_close(pool(c), pool(c.flip(-1)))
        torch.testing.assert_close(pool(c.repeat(1, 1, 2)), 2 * pool(c) - p[2])

    def test_restore(self):
        p = s.initialize(4)
        v, z, _ = s.score(Stub(), p, "hidden")
        a, _, _ = s.score(Stub(), p, "wrongPeer")
        b, w, _ = s.score(Stub(), p, "restored")
        torch.testing.assert_close(v[[1, 0, 3, 2]], a)
        torch.testing.assert_close(v, b)
        torch.testing.assert_close(z, w)
        v.sum().backward()
        self.assertTrue((p[0].grad.abs().sum((1, 2)) > 0).all())

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            s.index(torch.ones(2, 1, 3))
        with self.assertRaises(ValueError):
            s.encode(torch.zeros(4, 3))
