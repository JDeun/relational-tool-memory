"""Projection symmetries and grid domination under identical observations."""

import unittest

import numpy as np
import rtm_record_repair as trial


class Repair(unittest.TestCase):
    def test_exchange(self):
        rng = np.random.default_rng(1137)
        one, two, x = rng.random((3, 12, 2, 48))
        visible = rng.random((12, 48)) > 0.25
        for value in (one, two, x):
            value[:, 1][~visible] = value[:, 0][~visible]
        y = rng.integers(2, size=x.shape)
        base = one + (two - one) * x
        ref = trial.solve(base, one, two, y, visible)
        roles = trial.solve(*(z[:, ::-1] for z in (base, one, two, y)), visible)
        flip = trial.solve(*(1 - z for z in (base, one, two, y)), visible)
        for k, v in ref.items():
            np.testing.assert_allclose(v, roles[k][:, ::-1], rtol=0, atol=1e-12)
            np.testing.assert_allclose(v, 1 - flip[k], rtol=0, atol=1e-12)

    def test_grid(self):
        rng = np.random.default_rng(11371)
        for _ in range(48):
            a, c, b = rng.integers(0, 9, size=(3, 2, 1)) / 8
            x = np.clip(b, np.minimum(a, c), np.maximum(a, c))
            y = rng.integers(2, size=x.shape)
            options = trial.solve(x, a, c, y, np.array([True]))
            grid = np.indices((17, 17)).reshape(2, -1) / 16
            valid = np.all(
                (grid >= np.minimum(a, c)) & (grid <= np.maximum(a, c)), axis=0
            )
            for name, z in options.items():
                mask = valid.copy()
                if name != "both":
                    idx = int(name == "mean")
                    mask &= trial.axes(grid)[idx] == trial.axes(x)[idx]
                loss = ((grid[:, mask] - y) ** 2).mean(0)
                self.assertAlmostEqual(((z - y) ** 2).mean(), loss.min())

    def test_hidden(self):
        a = np.zeros((2, 1))
        b = 1 - a
        y = np.array([[1.0], [0.0]])
        results = trial.solve(a, a, b, y, np.array([False]))
        np.testing.assert_array_equal(results["contrast"], a)
        np.testing.assert_array_equal(results["both"], 0.5)
