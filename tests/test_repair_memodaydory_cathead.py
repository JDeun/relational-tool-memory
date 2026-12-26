"""CATHEAD tests on handcrafted fields, not the evaluation panel."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_cathead as c


class Dummy:
    def layer(self, x, index):
        if index != 0:
            raise ValueError(index)
        return x + x.cumsum(1) / 4


@unittest.skipIf(torch is None, "torch")
class Cathead(unittest.TestCase):
    def setUp(self):
        self.x = torch.eye(8, dtype=torch.float64)[None].repeat(2, 1, 1)
        self.roles = torch.tensor([[0, 1], [1, 0]])
        self.q = self.x.new_tensor([0.5, -0.75])

    def test_cubic(self):
        d = c.cubic(self.x, self.roles)
        self.assertEqual(d.shape, (2, 2, 73 * 9))
        self.assertTrue(torch.allclose(d.norm(dim=2), torch.ones_like(self.q)))
        idx = (9 + 8 + 2) * 9 + 7
        self.assertAlmostEqual(float(d[0, 0, idx] / d[0, 0, 0]), 0.5)
        self.assertAlmostEqual(float(d[0, 1, idx] / d[0, 1, 0]), -0.5)
        self.assertTrue(c.b.identical(d[0, 0], d[1, 1]))
        self.assertTrue(
            c.b.identical(d, c.cubic(self.x[:, [0, 3, 4, 1, 2, 5, 6, 7]], self.roles))
        )
        with self.assertRaises(ValueError):
            c.cubic(self.x, self.roles + 1)

    def test_isolated(self):
        slots = c.o.write(self.x, self.q, self.roles)
        _, joined = c.mix(Dummy(), slots)
        head = torch.arange(162, dtype=self.x.dtype)
        self.assertEqual(joined.shape, (2, 2, 162))
        for m in range(2):
            events = (c.b.history(m, 0), c.b.history(1 - m, 1))
            scores = c.alone(Dummy(), self.x, self.q, events, torch.arange(2), head)
            self.assertLess(c.equal_scores(scores, joined[:, m] @ head), 1e-9)

    def test_embedding_and_layer(self):
        slots = c.o.write(self.x, self.q, self.roles)
        hidden, d = c.mix(Dummy(), slots)
        self.assertTrue(
            torch.allclose(
                d[:, :, :81] * 2**0.5, c.o.before(self.x, self.q, self.roles)
            )
        )
        self.assertTrue(torch.allclose(d[:, :, 81:] * 2**0.5, c.o.crossed(hidden)))
        self.assertFalse(c.b.identical(hidden, slots))

    def test_scope(self):
        y = torch.tensor([[1, -1], [1, 1], [1, -1]])
        z = y.clone()
        z[:, 0] *= -1
        stats = c.count_edits(
            y, y, z, torch.tensor([[1, 0], [1, 0], [0, 0]], dtype=torch.bool)
        )
        self.assertEqual(
            stats,
            {
                "rows": 2,
                "required": 1,
                "movedRequired": 1,
                "unwanted": 1,
                "fixed": 1,
                "lost": 1,
            },
        )

    def test_sign_matters(self):
        with self.assertRaises(ArithmeticError):
            c.equal_scores(self.q * 1e-12, -self.q * 1e-12)
        with self.assertRaises(ArithmeticError):
            c.equal_scores(self.q, self.q + 1e-5)
