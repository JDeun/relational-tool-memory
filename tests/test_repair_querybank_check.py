"""Synthetic controls for independent query-marker reconstruction."""

import unittest

import numpy as np
from rtm_repair_querybank_check import reconstruct


class QueryReadback(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7173)
        self.hidden = rng.normal(size=(128, 2, 5, 6)).astype(np.float32)
        self.variants = np.tile([0, 1, 0, 1], 16)
        self.order = rng.permuted(
            np.arange(4) + 4 * (np.arange(128)[:, None] % 16), axis=1
        )
        self.u = rng.uniform(-1, 1, size=(4, 128))
        self.labels = self.assign()

    def assign(self):
        signs = np.array([[1, 1], [-1, -1], [-1, 1], [1, -1]])
        receipt = np.where(self.order % 4 < 2, 1, -1)
        labels = receipt * signs[:, self.variants[self.order]]
        return np.stack([labels, -labels], axis=2)

    def replay(self, **changes):
        inputs = {
            key: getattr(self, key)
            for key in ("hidden", "order", "variants", "labels", "u")
        }
        return reconstruct(**(inputs | changes))

    def test_against_midpoint_projection(self):
        parts, agreed, gated = self.replay()
        self.assertEqual(parts.shape, (4, 128, 2, 2))
        self.assertEqual(agreed.shape, (4, 128, 2))
        self.assertEqual(gated.shape, (4, 128, 2))
        x = self.hidden.astype(float)
        x /= np.linalg.norm(x, axis=-1, keepdims=True)
        expected = np.empty_like(parts)
        for w, i, j, v in np.ndindex(parts.shape):
            signs = self.labels[w, i, j]
            rows = self.variants[self.order[i]] == v
            (a,) = x[i, j, :4][rows & (signs > 0)]
            (b,) = x[i, j, :4][rows & (signs < 0)]
            d = (a - b) / 2
            score = (x[i, j, 4] - (a + b) / 2) @ d / (d @ d)
            expected[w, i, j, v] = np.clip(score, -1, 1)
        self.assertTrue((abs(expected) == 1).any())
        np.testing.assert_allclose(parts, expected, rtol=0, atol=2e-14)
        left, right = expected[..., 0], expected[..., 1]
        mean = np.where(left * right > 0, (left + right) / 2, 0)
        np.testing.assert_allclose(agreed, mean, rtol=0, atol=2e-14)
        np.testing.assert_allclose(
            gated, mean * (1 - abs(self.u))[..., None], rtol=0, atol=2e-14
        )

    def test_signs_and_gate_by_display(self):
        self.order[:] = np.arange(4)
        self.labels = self.assign()
        self.hidden.fill(0)
        self.hidden[:, :, :4, :2] = [[4, 0], [0, 2], [-1, 0], [0, -8]]
        self.hidden[:, 0, 4, :2] = [3, 4]
        self.hidden[:, 1, 4, :2] = [12, 5]
        self.u[:, :4] = [1, -1, 0, 0.25]
        part, agree, gated = self.replay()
        np.testing.assert_allclose(part[0, 0], [[3 / 5, 4 / 5], [-12 / 13, -5 / 13]])
        np.testing.assert_allclose(agree[0, 0], [0.7, -17 / 26])
        np.testing.assert_array_equal(agree[1], -agree[0])
        np.testing.assert_array_equal(agree[2:], 0)
        np.testing.assert_array_equal(gated[:, :2], 0)
        np.testing.assert_array_equal(gated[:, 2], agree[:, 2])
        np.testing.assert_allclose(gated[:, 3], agree[:, 3] * 0.75)

    def test_short_directions_and_agreement_cutoffs(self):
        self.order[:] = np.arange(4)
        self.labels = self.assign()
        self.hidden.fill(0)
        self.hidden[:, :, :4, :2] = [[1, 0], [0, 1], [-1, 0], [0, -1]]
        self.hidden[:, :, 4, :2] = [1, 1]
        self.hidden[0, :, 2, :2] = [1, 0]
        self.hidden[1, :, 2, :2] = [1, 1.9e-6]
        self.hidden[2, :, 2, :2] = [1, 2.1e-6]
        self.hidden[3, :, 4, :2] = [1, 5e-13]
        self.hidden[4, :, 4, :2] = [1, 2e-12]
        part, agree, _ = self.replay()
        np.testing.assert_array_equal(part[:, :2, :, 0], 0)
        np.testing.assert_array_equal(abs(part[:, 2, :, 0]), 1)
        np.testing.assert_array_equal(agree[:, 3], 0)
        self.assertGreater(agree[0, 4, 0], 0.49)
        self.assertLess(agree[0, 4, 1], -0.49)

    def test_invalid_inputs(self):
        order = self.order.copy()
        order[0, 1] = order[0, 0]
        labels = self.labels.copy()
        labels[:, 0, :, 0] *= -1
        broken = self.labels.copy()
        broken[1] = broken[0]
        for changes in (
            {"hidden": self.hidden[:, :1]},
            {"hidden": self.hidden.astype(float)},
            {"hidden": np.zeros_like(self.hidden)},
            {"hidden": np.full_like(self.hidden, np.nan)},
            {"order": order},
            {"variants": np.zeros_like(self.variants)},
            {"labels": self.labels[:, :, :1]},
            {"labels": labels},
            {"labels": broken},
            {"labels": np.repeat(self.labels[:, :, :1], 2, axis=2)},
            {"u": np.full_like(self.u, np.inf)},
            {"u": self.u + 2},
        ):
            with self.subTest(keys=list(changes)), self.assertRaises(ValueError):
                self.replay(**changes)
