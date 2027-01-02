"""Check the projection support features, ridge calibration and local actions."""

import unittest

import numpy as np
from rtm_repair_fitcase_check import features, fit, probability, select
from test_repair_livevalue_run import _fixture


class FitCase(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7291)
        self.data, *_, self.slot, _ = _fixture()
        self.data["index"] = np.column_stack(
            (self.data["route"], rng.integers(2, size=128))
        )
        self.data["historyIndex"] = np.array(list(np.ndindex(8, 2, 2, 2)))
        vec = rng.normal(size=(16, 4, 4, 8))
        vec /= np.linalg.norm(vec, axis=-1, keepdims=True)
        self.data["gram"] = vec @ vec.swapaxes(-1, -2)
        self.data["cross"] = rng.uniform(-0.8, 0.8, (128, 4, 4))
        self.hidden = rng.normal(size=(128, 2, 5, 12)).astype(np.float32)
        self.c = np.ones((17, 4, 2, 2, 2, 16, 2))

    def test_support_without_training_labels(self):
        data = self.data
        data["gram"][:, 0, 0, 2] = 1 - 5e-13
        data["gram"][:, 0, 2, 0] = 1 - 5e-13
        x, part = features(data, self.hidden)
        self.assertEqual(x.shape, (128, 2, 2, 7))
        self.assertFalse(x[:, :, 0, 3].any())
        for t, b, i in np.ndindex(128, 2, 2):
            num = data["cross"][t, :, i] - data["cross"][t, :, i + 2]
            den = 1 - data["gram"][self.slot[t], :, i, i + 2]
            p = part[t, b, i]
            signed = np.sign(p) if abs(p) > 1e-12 else 0
            channel = np.where(den > 1e-12, np.clip(num / den, -1, 1), 0)
            np.testing.assert_allclose(
                x[t, b, i], [1, abs(p), p**2, *(signed * (-1) ** b * channel)]
            )
        data["index"] = data["index"][:, :2]
        data["receipt"][::2] *= -1
        flipped, new = features(data, self.hidden)
        np.testing.assert_array_equal(x, flipped)
        np.testing.assert_array_equal(new, part * [-1, 1])

    def test_ridge_solution_and_clipping(self):
        train = [(self.data, self.hidden), (self.data, np.ones_like(self.hidden))]
        beta = fit(train)
        self.assertEqual(beta.shape, (2, 7))
        self.assertFalse(beta[0, 3:].any())
        x, part = features(self.data, self.hidden)
        labels = (1 - 2 * self.data["index"][:, 2:3]) * np.array([1, -1])
        choice = np.where(abs(part) > 1e-12, np.sign(part), 0)
        y = (1 + choice * labels[..., None]) / 2
        z = x.reshape(-1, 7)
        for i, count in enumerate((3, 7)):
            a = z[:, :count]
            gram = a.T @ a + 8 * np.eye(count)
            gram[0, 0] += len(a) - 8
            b = a.T @ y.ravel()
            b[0] += 0.5 * len(a)
            np.testing.assert_allclose(
                beta[i, :count], np.linalg.solve(gram, b), atol=1e-11, rtol=0
            )
        pred = probability(x, beta)
        np.testing.assert_allclose(pred, np.stack([(x @ b).clip(0, 1) for b in beta]))
        beta[:, 0] = [-100, 100]
        pred = probability(x, beta)
        self.assertFalse(pred[0].any())
        self.assertTrue((pred[1] == 1).all())

    def test_paths_and_display_locality(self):
        part = np.tile([[0.9, -0.3], [0.3, -0.9]], (128, 1, 1))
        u = np.tile([0.9, 0.8], (128, 2, 1))
        self.c[..., 3, 0] = 0.75
        self.c[..., 4, 0] = 0.75 - 2e-12
        self.c[..., 5, 1] = 0.75 - 5e-13
        expected = np.tile([1, 2], (544, 128, 1))
        expected[:, self.slot == 3] = [2, 1]
        expected[:, self.slot == 4] = 0
        self.c[-1, -1, -1, -1, -1] = 0.5
        expected[-1] = 0
        np.testing.assert_array_equal(select(u, part, self.c, self.slot), expected)
        self.c[:] = 1
        u[:4, 0] = [[0.5, 0.5 + 4e-13], [0.7, 0.7 + 4e-13], [0.3, 0.1], [0.6, 0.2]]
        part[3, 0] = [0.4, -0.4 - 9e-13]
        chosen = select(u, part, self.c, self.slot)
        np.testing.assert_array_equal(chosen[0, :4, 0], [0, 3, 0, 3])
        self.assertTrue((chosen[..., 1] == 2).all())

    def test_validation(self):
        u = np.ones((128, 2, 2))
        for args in (
            (u[:1], u, self.c, self.slot),
            (u, -u * 2, self.c, self.slot),
            (u, u, self.c[0], self.slot),
            (u, u, self.c, self.slot - 1),
            (u, u, self.c * np.nan, self.slot),
        ):
            with self.assertRaises(ValueError):
                select(*args)
        with self.assertRaises(ValueError):
            fit([])
        with self.assertRaises(ValueError):
            probability(u, np.zeros((2, 7)))
