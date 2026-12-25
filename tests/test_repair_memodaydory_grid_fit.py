"""Synthetic primal checks of signed layer replacement and balanced reads."""

import unittest

import numpy as np
from rtm_repair_memodaydory_grid_fit import fit


def _unit(x):
    x = x.astype(np.float64)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(n == 0, 1.0, n)


def _batch(width):
    rng = np.random.default_rng(101987)
    x, z, *remaining = rng.standard_normal((9, 8, 16, width), dtype=np.float32)
    x[0, 0] = 0
    z[1, 0] = 0
    return x, z, rng.random((8, 16)) < 0.35, np.stack(remaining)


class GridFit(unittest.TestCase):
    def test_truncated_primal_ridge_and_signed_order(self):
        width = 13
        x, z, y, other = _batch(width)
        model = fit(x, z, y, other)
        shapes = {
            "center": (2, width),
            "residual": (2, width),
            "left": (2, width, 8),
            "right": (2, 8, width),
            "scale": (2,),
            "read": (8, width),
        }
        self.assertEqual(model.keys(), shapes.keys())
        for k, shape in shapes.items():
            self.assertEqual(model[k].shape, shape)
            self.assertEqual(model[k].dtype, np.float64 if k == "read" else np.float32)
        for i, mask in enumerate((y, ~y)):
            rows = _unit(x[mask])
            shifts = _unit(z[mask]) - rows
            center = rows.mean(0)
            residual = shifts.mean(0)
            np.testing.assert_allclose(model["center"][i], center, rtol=1e-6)
            np.testing.assert_allclose(model["residual"][i], residual, rtol=1e-6)
            np.testing.assert_allclose(
                model["scale"][i],
                np.linalg.norm(z[mask].astype(float), axis=1).mean(),
                rtol=1e-6,
            )
            centered = rows - center
            gram = centered.T @ centered
            _, v = np.linalg.eigh(gram)
            projector = v[:, -8:] @ v[:, -8:].T
            coef = projector @ np.linalg.solve(
                gram + np.eye(width), centered.T @ (shifts - residual)
            )
            np.testing.assert_allclose(
                model["left"][i] @ model["right"][i], coef, rtol=1e-5, atol=2e-7
            )

    def test_all_eight_balanced_primal_readouts(self):
        x, z, y, other = _batch(6)
        model = fit(x, z, y, other)
        weights = y.size / (2 * np.where(y.ravel(), y.sum(), (~y).sum()))
        for i, site in enumerate((x, *other)):
            features = _unit(site).reshape(-1, 6)
            lhs = features.T * weights
            expected = np.linalg.solve(
                lhs @ features + np.eye(6), lhs @ np.where(y.ravel(), 1.0, -1.0)
            )
            np.testing.assert_allclose(
                model["read"][i], expected, atol=1e-12, rtol=1e-12
            )

    def test_zero_states_and_singleton_support(self):
        x, z, y, other = _batch(4)
        y[:] = False
        y[0, 0] = True
        x.fill(0)
        z.fill(0)
        model = fit(x, z, y, other)
        self.assertFalse(model["scale"].any())
        self.assertFalse(model["right"].any())
        self.assertFalse(model["left"][:, :, 4:].any())
        self.assertFalse(model["read"][0].any())
        self.assertTrue(all(np.isfinite(v).all() for v in model.values()))

    def test_invalid_inputs(self):
        x, z, y, other = _batch(7)
        for args in (
            (x.astype(float), z, y, other),
            (x, z, y.astype(np.int8), other),
            (x, z, np.zeros_like(y), other),
            (x, z, y, other[:6]),
            (x, z[:, :15], y, other),
        ):
            with self.assertRaises(ValueError):
                fit(*args)
        z[1, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            fit(x, z, y, other)
