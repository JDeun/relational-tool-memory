import json
import unittest
from itertools import product

import numpy as np

from research.runtime import rtm_validity_score as m


class ValidityScore(unittest.TestCase):
    def setUp(self):
        e, c, r, q = np.array(list(product(range(2), repeat=4))).T
        y = e == c
        weights, target = [], []
        for a, b in ((0.65, 0.75), (0.65, 0.5), (0.8, 0.9), (0.8, 0.5)):
            w = np.where(r == c, a, 1 - a) * np.where(q == c, b, 1 - b) / 4
            weights.append(w)

            def conditional(keys, w=w):
                # Enumerate the visible atoms independently of a posterior formula.
                return np.array(
                    [np.average(y[keys == k], weights=w[keys == k]) for k in keys]
                )

            first = conditional(2 * e + r)
            both = conditional(4 * e + 2 * r + q)
            target.append([first, both, both[np.arange(16) ^ 1], both])
        self.target = np.array(target)
        self.args = np.array(weights), y, self.target, e, r, q
        self.oracle = np.broadcast_to(self.target[:, :, None], m.SHAPE).copy()

    def test_exact_oracle_and_conflicts(self):
        result = m.metrics(self.oracle, *self.args)
        json.dumps(result, allow_nan=False)
        np.testing.assert_allclose(result["brier"], result["irreducible"], atol=1e-15)
        np.testing.assert_array_equal(result["excess"], np.zeros((2, 2)))
        np.testing.assert_allclose(result["brier"][1], [0.16, 0.16])
        self.assertLess(result["brier"][0][1], 0.16)
        np.testing.assert_allclose(
            result["flip"], [[0.8, 4 / 13], [0.2, 9 / 13]], atol=1e-15
        )
        self.assertEqual(result["restoreError"], 0)
        self.assertLess(result["placeboError"], 1e-15)
        self.assertGreater(result["corruptionChange"], 0)
        np.testing.assert_allclose(m.metrics(0.5, *self.args)["brier"], 0.25)

    def test_corrupt_and_restore_are_not_scored(self):
        expected = m.metrics(self.oracle, *self.args)
        changed = self.oracle.copy()
        changed[2:, 2] = 0
        changed[2:, 3] = 1
        got = m.metrics(changed, *self.args)
        for k in ("brier", "excess", "flip"):
            self.assertEqual(got[k], expected[k])
        self.assertGreater(got["restoreError"], 0.9)
        self.assertGreater(got["placeboError"], 0.7)

    def test_known_ridge_and_raw_off(self):
        # The centered predictor has covariance equal to its variance with y.
        x = self.oracle[..., None] - 0.3
        result = m.score(x, *self.args)
        fit = result["fit"]
        t = self.target[:2, :2]
        scale = np.sqrt((((t - 0.5) ** 2) * self.args[0][:2, None]).sum() / 4)
        self.assertAlmostEqual(fit["scale"], scale)
        self.assertAlmostEqual(fit["coefficients"][0], scale / (1 + 1e-4))
        self.assertAlmostEqual(fit["intercept"], 0.5)
        self.assertAlmostEqual(result["off"], 0.5 - 0.2 / (1 + 1e-4))
        self.assertLess(fit["stationarity"], 1e-12)
        np.testing.assert_allclose(
            result["pred"], 0.5 + (self.oracle - 0.5) / (1 + 1e-4)
        )
        result.pop("pred")
        json.dumps(result, allow_nan=False)

    def test_rotation_pooling_and_rounding(self):
        y = self.oracle - 0.5
        x = (1 + 1e-4 * y)[..., None]
        exact = m.score(x, *self.args)["collision"]
        noise = np.asarray(m.metrics(self.oracle, *self.args)["irreducible"])
        np.testing.assert_allclose(exact["fp64"], 0, atol=1e-20)
        np.testing.assert_allclose(exact["fp16"], 0.25 - noise, atol=1e-14)
        # Uniform hidden orientation cannot be used as an extra lookup key.
        e = self.args[3]
        one = np.broadcast_to(e * 2 - 1, m.SHAPE)
        z = one * np.array([1, -1, 0])[None, None, :, None]
        # The first two rotations have opposite codes for the same posterior.
        stacked = np.stack([z, np.broadcast_to(self.args[4], m.SHAPE)], -1)
        pooled = m.score(stacked.astype(float), *self.args)["collision"]
        np.testing.assert_allclose(pooled["fp64"], 0.25 - noise, atol=1e-14)

    def test_constant_head_and_training_isolation(self):
        x = np.full((*m.SHAPE, 2), [0.6, -0.2])
        fit = m.score(x, *self.args)
        self.assertEqual(fit["fit"]["scale"], 1)
        np.testing.assert_array_equal(fit["fit"]["coefficients"], [0, 0])
        np.testing.assert_allclose(fit["pred"], 0.5)
        x[..., 1] = self.oracle
        before = m.score(x, *self.args)
        x[2:] = -25
        x[:, 2:] = 15
        after = m.score(x, *self.args)
        self.assertEqual(before["fit"], after["fit"])
        self.assertEqual(before["off"], after["off"])
        np.testing.assert_array_equal(before["pred"][:2, :2], after["pred"][:2, :2])
        self.assertEqual(after["pred"][2:, :2].max(), 0)
        self.assertEqual(after["pred"][:, 2:].min(), 1)

    def test_invalid_and_unobservable(self):
        for x in (
            self.oracle,
            self.oracle[..., None].astype(np.float32),
            np.array(1.0),
        ):
            with self.assertRaises(ValueError):
                m.score(x, *self.args)
        with self.assertRaises(ValueError):
            m.metrics(np.nan, *self.args)
        with self.assertRaises(ArithmeticError):
            m.metrics(np.broadcast_to(self.args[1], m.SHAPE), *self.args)
