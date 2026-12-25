import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_switch_bounds as path


@unittest.skipIf(torch is None, "requires torch")
class Bound(unittest.TestCase):
    def test_grid(self):
        z = torch.cartesian_prod(*[torch.arange(-3, 4, dtype=torch.float64)] * 3)
        c = z.new_tensor([2, -3, 1])
        for center in (z[0], z[123], z[171], z[-1]):
            out = path.bounds(z, center, c, z[:, 1])
            bits = path.decisions(out)
            self.assertTrue(bits[:, 3:].all())
            self.assertTrue((~bits[:, 0] | bits[:, 2]).all())
            self.assertTrue((~bits[:, 1] | ~bits[:, 2]).all())
            self.assertFalse((bits[:, :2].sum(-1) > 1).any())

    def test_quadratic(self):
        rng = torch.Generator().manual_seed(81)

        def sample(*shape):
            return torch.randn(*shape, dtype=torch.float64, generator=rng)

        x, w, b, x0, c, a = (
            sample(7, 6),
            sample(19, 6),
            sample(19),
            sample(6),
            sample(19),
            sample(7),
        )
        z0 = w @ x0 + b
        out = path.bounds(x @ w.T + b, z0, c, a)
        for k, q in (("low", c.clamp_max(0)), ("high", c.clamp_min(0))):
            gram = w.T @ (q[:, None] * w)
            delta = x - x0
            value = out["linear"] + (delta @ gram * delta).sum(-1)
            torch.testing.assert_close(value, out[k])

    def test_margin(self):
        z = torch.zeros(3, 4, dtype=torch.float64)
        bits = path.decisions(
            path.bounds(z, z[0], z[0], z.new_tensor([-1e-6, 0, 1e-6]))
        )
        self.assertFalse(bits[:, :2].any())
        with self.assertRaises(ValueError):
            path.bounds(z.float(), z[0], z[0], z[:, 0])
