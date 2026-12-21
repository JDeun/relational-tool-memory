"""Synthetic controls for the paired query edit."""

import unittest

import torch
from rtm_repair_queryshift_layer import shift


class QueryShift(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(7252)
        self.hidden = torch.randn((8, 5, 7), generator=self.rng)
        self.signs = torch.tensor([[1, 1, -1, -1]]).expand(8, -1)
        self.variant = torch.tensor([[0, 1, 0, 1]]).expand(8, -1)
        self.d = torch.linspace(-1, 1, 8, dtype=torch.double)
        axis = torch.randn(7, generator=self.rng, dtype=torch.double)
        self.axis = axis / axis.norm()

    def apply(self, polarity=1, **changes):
        args = {
            name: getattr(self, name)
            for name in ("hidden", "signs", "variant", "d", "axis")
        }
        return shift(**(args | changes), polarity=polarity)

    def test_geometry_and_signs(self):
        edited, parts = self.apply()
        original = self.hidden[:, 4]
        self.assertEqual(edited.dtype, torch.float32)
        self.assertEqual(parts.dtype, torch.float64)
        self.assertEqual(parts.shape, (8, 2))
        self.assertTrue((parts.abs() <= 1).all())
        self.assertTrue((parts.abs() == 1).any())
        delta = (edited.double() - original) / original.double().norm(
            dim=1, keepdim=True
        )
        self.assertTrue((delta.norm(dim=1) <= 0.1000001).all())
        self.assertTrue(((delta * original).sum(1).abs() < 1e-6).all())
        self.assertTrue(((delta @ self.axis).abs() < 1e-7).all())
        swapped, negative = self.apply(signs=-self.signs, d=-self.d)
        torch.testing.assert_close(negative, -parts)
        torch.testing.assert_close(swapped, edited)
        reverse, _ = self.apply(-1)
        torch.testing.assert_close(edited + reverse, 2 * original, atol=3e-7, rtol=1e-7)
        blank, baseline = self.apply(0)
        self.assertTrue(torch.equal(blank, original))
        self.assertTrue(torch.equal(baseline, parts))

    def test_rotations_scaling_and_permutation(self):
        edited, part = self.apply()
        # Reflect along a unit vector. Reflection plus a coordinate swap
        # is a proper rotation in the plane spanned by the two normals.
        z = torch.randn(7, generator=self.rng, dtype=torch.double)
        rotation = torch.eye(7, dtype=torch.double) - 2 * torch.outer(z, z) / (z @ z)
        rotation = rotation[:, [1, 0, 2, 3, 4, 5, 6]]
        scales = torch.tensor([0.125, 16, 0.5, 4, 2], dtype=torch.double)[:, None]
        order = [3, 0, 2, 1]
        hidden = (self.hidden.double() @ rotation) * scales
        moved, after = self.apply(
            hidden=hidden[:, [*order, 4]].float(),
            axis=self.axis @ rotation,
            signs=self.signs[:, order],
            variant=self.variant[:, order],
        )
        torch.testing.assert_close(after, part, atol=3e-7, rtol=0)
        torch.testing.assert_close(
            moved.double(), edited.double() @ rotation * 2, atol=1e-6, rtol=1e-6
        )

    def test_parallel_and_oblique_axis_and_length_cap(self):
        basis = torch.eye(7)
        self.hidden = torch.stack(
            [basis[2], basis[3], -basis[2], -basis[3], 5 * basis[0]]
        ).expand(8, -1, -1)
        self.d = torch.tensor([1, -1, 0, 0.1, 0.5, 0.25, 0.01, -0.01])
        mixed = (basis[0] + basis[2]).double()
        result, part = self.apply(axis=mixed / mixed.norm())
        self.assertTrue((part == 0).all())
        expected = (
            self.hidden[:, 4] + 5 * (self.d[:, None] / 2).clamp(-0.1, 0.1) * basis[3]
        )
        torch.testing.assert_close(result, expected)
        self.assertGreater(result[0].norm().item(), 5)
        parallel = self.apply(axis=basis[0])[0]
        torch.testing.assert_close(
            parallel[0], 5 * basis[0] + 0.5 * (basis[2] + basis[3]) / 2**0.5
        )
        almost = basis[0].double() + 5e-7 * basis[2]
        torch.testing.assert_close(self.apply(axis=almost / almost.norm())[0], parallel)

    def test_identical_and_tiny_contrasts(self):
        self.hidden[:, 2] = self.hidden[:, 0]
        self.hidden[:, 1] = torch.eye(7)[0]
        self.hidden[:, 3] = self.hidden[:, 1] + 1.9e-6 * torch.eye(7)[1]
        self.hidden[:, 4] = torch.eye(7)[1]
        _, part = self.apply()
        self.assertTrue((part == 0).all())
        self.hidden[:, 3, 1] = 2.1e-6
        _, part = self.apply()
        self.assertTrue((part[:, 1] == -1).all())

    def test_invalid_fields(self):
        for key, bad in (
            ("hidden", self.hidden.double()),
            ("hidden", self.hidden[:, :4]),
            ("hidden", self.hidden * 0),
            ("hidden", self.hidden * torch.nan),
            ("signs", self.signs.abs()),
            ("signs", self.signs * 0),
            ("variant", self.variant * 0),
            ("variant", self.variant + 1),
            ("axis", self.axis * 2),
            ("axis", self.axis * torch.nan),
            ("axis", torch.empty(7, device="meta")),
            ("d", self.d * 1.1),
            ("d", self.d * torch.inf),
            ("d", self.d[:, None]),
            ("polarity", 2),
            ("polarity", True),
            ("polarity", 1.0),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.apply(**{key: bad})
