"""Hand-built checks of binding, scope and direct equivalence."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_outrigger as o


@unittest.skipIf(torch is None, "torch")
class Outrigger(unittest.TestCase):
    def setUp(self):
        self.x = torch.eye(8, dtype=torch.float64)[None].repeat(2, 1, 1)
        self.roles = torch.tensor([[0, 1], [0, 1]])
        self.gate = self.x.new_tensor([1.0, -1.0])

    def test_write_matches_direction_and_preserves_prefix(self):
        states = o.write(self.x, self.gate, self.roles)
        self.assertEqual(states[:, :, -1].argmax(2).tolist(), [[2, 4], [4, 2]])
        self.assertTrue(
            o.b.identical(states[:, :, :7], self.x[:, None, :7].expand(-1, 2, -1, -1))
        )
        self.assertTrue(o.b.identical(self.x[0], torch.eye(8, dtype=torch.float64)))

    def test_role_edit_does_not_leak(self):
        self.gate *= 0.75
        original = o.write(self.x, self.gate, self.roles)
        self.roles[1, 0] = 1
        edited = o.write(self.x, self.gate, self.roles)
        self.assertTrue(o.b.identical(original[0], edited[0]))
        self.assertTrue(o.b.identical(original[1, 1], edited[1, 1]))
        self.assertTrue(o.b.identical(original[1, 1], edited[1, 0]))
        self.assertFalse(o.b.identical(original[1, 0], edited[1, 0]))
        self.assertEqual(edited[1, 0, -1, 2].item(), 0.875)

    def test_equivalent_features_and_products(self):
        q = self.x.new_tensor([0.5, 0.0])
        a = o.crossed(o.write(self.x, q, self.roles))
        self.assertEqual(a.shape, (2, 2, 81))
        self.assertTrue(o.b.identical(a, o.before(self.x, q, self.roles)))
        self.assertTrue(torch.allclose(a.norm(dim=2), torch.ones_like(q[:, None])))
        self.assertAlmostEqual(float(a[0, 0, 17 + 8 * 2 + 6] / a[0, 0, 0]), 0.75)
        self.assertAlmostEqual(float(a[0, 0, 17 + 8 * 4 + 6] / a[0, 0, 0]), 0.25)
        self.assertTrue(o.b.identical(a[1, 0], a[1, 1]))

    def test_boundary_and_invalid_design(self):
        q = self.x.new_tensor([-1.0, -0.0, 0.0, 0.01, 1.0])
        self.assertEqual(o.hard(q).tolist(), [-1.0, -1.0, -1.0, 1.0, 1.0])
        self.assertEqual(o.hard(q).dtype, q.dtype)
        with self.assertRaises(ValueError):
            o.design(self.x, self.x[:, :2])
