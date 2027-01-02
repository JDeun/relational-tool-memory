"""Synthetic projection, class balancing and tool-isolation checks."""

import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_ladder_fit import fold


def _batch():
    rng = np.random.default_rng(61113)
    h = rng.standard_normal((5, 8, 6, 2, 2, 9), dtype=np.float32)
    h[:, 2, 4, 0, 1] = 0
    y = rng.random((8, 6, 2)) < 0.35
    return h, y


def _unit(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(n == 0, 1.0, n)


@unittest.skipIf(torch is None, "requires torch")
class LadderFit(unittest.TestCase):
    def test_independent_group_center_and_primal_readout(self):
        h, y = _batch()
        w = fold(h, y, 4)
        self.assertEqual(
            w.keys(),
            {"direction", "read", "center", "residual", "left", "right", "scale"},
        )
        self.assertEqual(w["direction"].shape, (2, 2, 9))
        self.assertEqual(w["direction"].dtype, np.float32)
        self.assertEqual(w["read"].shape, (5, 9))
        self.assertEqual(w["read"].dtype, np.float64)
        indices = [i for i in range(8) if i != 4]
        normalized = _unit(h.astype(float))
        for layer in range(5):
            by_class = [[[], []], [[], []]]
            features, truth = [], []
            for tool in indices:
                for lang in range(2):
                    batch = normalized[layer, tool, :, lang].reshape(12, 9)
                    center = batch.mean(axis=0)
                    for row, vec in enumerate(batch):
                        context, option = divmod(row, 2)
                        a, b = y[tool, context]
                        sign = int(y[tool, context, option])
                        by_class[int(a != b)][sign].append(vec - center)
                        features.append(vec)
                        truth.append(sign)
            if layer in (0, 3):
                for cls, (neg, pos) in enumerate(by_class):
                    expected = (np.mean(pos, axis=0) - np.mean(neg, axis=0)) / 2
                    np.testing.assert_allclose(
                        w["direction"][int(layer == 3), cls], expected, atol=1e-7
                    )
            x = np.stack(features)
            labels = np.array(truth)
            weights = len(labels) / (2 * np.bincount(labels)[labels])
            lhs = x.T * weights
            expected = np.linalg.solve(lhs @ x + np.eye(9), lhs @ (2 * labels - 1))
            np.testing.assert_allclose(w["read"][layer], expected, atol=1e-12)
        x, z = normalized[[1, 3]][:, indices].reshape(2, -1, 9)
        np.testing.assert_allclose(w["center"], x.mean(axis=0), atol=1e-7)
        np.testing.assert_allclose(w["residual"], (z - x).mean(axis=0), atol=1e-7)

    def test_excluded_tool_cannot_change_any_coefficient(self):
        h, y = _batch()
        before = fold(h, y, 3)
        h[:, 3] = 13
        y[3] = ~y[3]
        after = fold(h, y, 3)
        for key, x in before.items():
            self.assertEqual(x.tobytes(), after[key].tobytes())

    def test_missing_class_sign_and_permutation(self):
        h, y = _batch()
        y[:] = False
        y[:, 1, 1] = True
        w = fold(h, y, 0)
        self.assertFalse(w["direction"][:, 0].any())
        self.assertTrue(w["direction"][:, 1].any())
        swapped = fold(h[:, :, :, :, ::-1], y[:, :, ::-1], 0)
        np.testing.assert_allclose(w["direction"], swapped["direction"], atol=1e-7)
        np.testing.assert_allclose(w["read"], swapped["read"], atol=1e-12)
        y.fill(True)
        constant = fold(h, y, 0)
        self.assertFalse(constant["direction"].any())
        self.assertFalse(constant["read"].any())

    def test_validation(self):
        h, y = _batch()
        for args in (
            (h[:-1], y, 0),
            (h.astype(float), y, 0),
            (h, y.astype(float), 0),
            (h, y, True),
            (h, y, 8),
        ):
            with self.assertRaises(ValueError):
                fold(*args)
        h[0, 1, 0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            fold(h, y, 0)
