import unittest

import rtm_repair_memodaydory_lion as l
import torch


class Online(unittest.TestCase):
    def test_running(self):
        w = torch.tensor([[2.0, 1.0, 2.0, 3.0]], dtype=l.DT)
        v = torch.tensor([[-1.0, -1.0, 1.0, 1.0]], dtype=l.DT)
        z = 0.0
        for r, x in zip(l.cumulative(w).flatten(), v.flatten(), strict=True):
            z = z + r * (x - z)
        self.assertAlmostEqual(float(z), 0.25)
        self.assertAlmostEqual(float(l.direct_sum(w, v).item()), 0.25)
        with self.assertRaises(ValueError):
            l.cumulative(w * 0)

    def test_polarity(self):
        w = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=l.DT)
        self.assertEqual(l.weights(w, "reverse").tolist(), [[4.0, 3.0, 2.0, 1.0]])
        self.assertEqual(l.weights(w, "uniform").tolist(), [[1.0, 1.0, 1.0, 1.0]])
        with self.assertRaises(ValueError):
            l.weights(w, "other")

    def test_split(self):
        toy = {"counts": [[i, 1, 0, 0] for i in range(16)]}
        x = l.batch(toy, train=True)
        z = l.batch(toy)
        self.assertTrue(bool((x.payload.prod(1) == -1).all()))
        self.assertTrue(bool((z.payload.prod(1) == 1).all()))
        self.assertTrue(
            torch.equal(l.batch(toy, edit=True).weights, z.weights.roll(256, 0))
        )
        self.assertEqual(int(x.ids[:, 4].max()), 7)
        self.assertEqual(int(z.ids[:, 4].min()), 13)
        self.assertTrue(bool((z.ids[:, -1] == 24).all()))

    def test_linear_projection(self):
        x = torch.eye(8, dtype=l.DT)[None]
        self.assertEqual(
            l.projected(x, [1, 2, 3, 4, 5, 6, 7, 8, -1]).tolist(),
            [[0.0, 1.0, 2.0, 3.0]],
        )
