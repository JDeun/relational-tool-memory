import unittest

import torch

from research.runtime.rtm_wide_interaction import basis, controls, interaction, triple


class HiddenTest(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(5509)
        self.d = torch.randn(16, 40, generator=rng, dtype=torch.float64)
        self.z = torch.randn(7, 8, 2, generator=rng, dtype=torch.float64)

    def test_span(self):
        q = basis(self.d)
        torch.testing.assert_close(q.T @ q, torch.eye(16, dtype=q.dtype))
        torch.testing.assert_close(self.d @ q @ q.T, self.d)
        self.assertTrue(((self.d @ q).diag() > 0).all())
        self.d[-1] = self.d[0]
        with self.assertRaises(ValueError):
            basis(self.d)

    def test_raw(self):
        mass = torch.full((1, 8, 2), 0.1, dtype=torch.float64)
        q = basis(self.d)
        vals, coeff, z = controls(self.z, mass, self.d @ q)

        def result(x):
            delta = (4 * x.tanh()).exp() - 1
            denom = 0.8 + ((delta + 1) * mass).sum(-1, keepdim=True)
            return (mass * delta / denom).flatten(1) @ self.d @ q

        a, b, c = triple(self.z).chunk(3)
        torch.testing.assert_close(vals, result(a) - result(b) - result(c))
        torch.testing.assert_close(z.reshape_as(a), a)
        torch.testing.assert_close(coeff @ (self.d @ q), vals)

    def test_ablations(self):
        for a in ([1, 0], [0, 1]):
            z = self.z * self.z.new_tensor(a)
            x = triple(z)
            y = (x + 1).cos().flatten(1)
            torch.testing.assert_close(
                interaction(y, torch.ones_like(y[:1]).cos()), torch.zeros_like(y[:7])
            )
        with self.assertRaises(ValueError):
            triple(self.z.float())
