import unittest

import numpy as np
from switch_axes import axes, joint, patch, random_axes


class SwitchAxesTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(490801001)
        self.dst, self.src = self.rng.normal(size=(2, 11, 7))
        self.a, self.b, self.c = np.eye(7)[:3]
        self.oblique = np.stack((self.a, 0.6 * self.a + 0.8 * self.b))

    def test_contrast_order_and_equal_weight(self):
        x = np.broadcast_to(self.dst[:, None, None], (11, 2, 2, 7)).copy()
        x[:, 1] += 2 * self.a
        x[:, :, 1] += 3 * self.b
        x[:, 1, 1] += 4 * self.c
        expected = np.stack((2 * self.a + 2 * self.c, 3 * self.b + 2 * self.c))
        expected /= np.linalg.norm(expected, axis=1)[:, None]
        np.testing.assert_allclose(axes(x), expected, atol=1e-14)
        self.assertEqual(axes(x.astype(np.float32)).dtype, np.float64)

    def test_patch_oracle_and_reversal(self):
        before = self.dst.copy()
        result = patch(self.dst, self.src, self.oblique[1])
        expected = self.dst.copy()
        for i, (dst, src) in enumerate(zip(self.dst, self.src, strict=True)):
            for j in range(2):
                expected[i, j] = src[j] + (dst[0] - src[0]) * (0.64, -0.48)[j]
                expected[i, j] += (dst[1] - src[1]) * (-0.48, 0.36)[j]
        np.testing.assert_allclose(result, expected, atol=1e-14)
        np.testing.assert_allclose(
            patch(result, self.dst, self.oblique[1]), before, atol=1e-14
        )
        np.testing.assert_array_equal(self.dst, before)

    def test_oblique_projector_and_rank_loss(self):
        expected = self.dst.copy()
        expected[:, :2] = self.src[:, :2]
        np.testing.assert_allclose(
            joint(self.dst, self.src, self.oblique), expected, atol=1e-14
        )
        u = self.oblique[1]
        actual = joint(self.dst, self.src, np.stack((u, -u)))
        np.testing.assert_allclose(actual, patch(self.dst, self.src, u), atol=1e-14)
        sequential = patch(patch(self.dst, self.src, self.a), self.src, u)
        self.assertFalse(np.allclose(sequential, expected))

    def test_rotation_and_change_of_basis(self):
        q, _ = np.linalg.qr(self.rng.normal(size=(7, 7)))
        transformed = np.array([[2, 3], [1, 2]]) @ self.oblique @ q
        expected = joint(self.dst, self.src, self.oblique) @ q
        np.testing.assert_allclose(
            joint(self.dst @ q, self.src @ q, transformed), expected, atol=1e-13
        )
        np.testing.assert_allclose(
            patch(self.dst @ q, self.src @ q, self.a @ q),
            patch(self.dst, self.src, self.a) @ q,
            atol=1e-13,
        )

    def test_random_controls(self):
        for base in (self.oblique, np.stack((self.a, self.a))):
            u = random_axes(base, 490801001)
            np.testing.assert_array_equal(random_axes(base, 490801001), u)
            np.testing.assert_allclose(u @ u.T, np.eye(2), atol=1e-14)
            np.testing.assert_allclose(u @ base.T, 0, atol=1e-14)

    def test_invalid_and_cancelling_contrasts(self):
        x = np.zeros((2, 2, 2, 7))
        x[:, 1, 0] = self.a
        x[:, 1, 1] = -self.a + 1e-11 * self.c
        for bad in (x, x[:0], x[:, :1], np.full_like(x, np.nan)):
            with self.assertRaises(ValueError):
                axes(bad)
        with self.assertRaises(ValueError):
            patch(self.dst, self.src, 2 * self.a)
        with self.assertRaises(ValueError):
            joint(self.dst, self.src[:1], self.oblique)
        with self.assertRaises(ValueError):
            random_axes(self.oblique[:, :4], 490801001)
