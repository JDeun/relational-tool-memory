import unittest

import rtm_repair_memodaydory_bellatrix as b
import torch


class TestHorizons(unittest.TestCase):
    def test_mass(self):
        c, h = b.sample(1, 7)
        self.assertEqual(int(c.sum()), 7)
        self.assertEqual(len(h), 2)
        self.assertTrue(all(bool((r <= 8 * c).all()) for r in h))

    def test_heads(self):
        x = b.y.signs(torch.tensor([1, 6]))
        t = torch.arange(33, dtype=b.u.DT) / 40
        ctx = b.u.context(41, x)
        ref = b.predict(ctx, x, t, "matrix")
        self.assertEqual(ref.shape, (2, 2))
        for k in ("exact", "literal"):
            torch.testing.assert_close(ref, b.predict(ctx, x, t, k), rtol=0, atol=1e-12)

    def test_target_choice(self):
        w = torch.ones(2, 2, dtype=torch.long)
        h = [torch.tensor([[3, 4], [3, 3]]), torch.tensor([[1, 1], [4, 5]])]
        ok = torch.ones(2, dtype=torch.bool)
        self.assertEqual(b.select([0, 1], w, h, ok, (0,)), 0)
        self.assertEqual(b.select([0, 1], w, h, ok, (0, 1)), 1)

    def test_two_biases(self):
        t = torch.zeros(33, dtype=b.u.DT)
        t[-1] = 2
        out = b.head(torch.zeros(1, 8, dtype=b.u.DT), t)
        self.assertEqual(float(out[0, 0]), 0.5)
        self.assertGreater(float(out[0, 1]), 0.8)

    def test_silence(self):
        x = b.y.signs(torch.tensor([1, 6]))
        t = torch.arange(33, dtype=b.u.DT) / 40
        out = b.predict(b.u.context(16, x), x, t, "remove")
        torch.testing.assert_close(out[0], out[1], rtol=0, atol=1e-12)
