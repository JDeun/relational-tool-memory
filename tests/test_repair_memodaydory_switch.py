"""Synthetic paired inputs for the answer-state difference study."""

import unittest

import numpy as np
from rtm_repair_memodaydory_switch import features, predict
from rtm_repair_memodaydory_switchcheck import verify


def synthetic():
    layout = ((np.arange(32) * 13 + 7) % 32).reshape(8, 4)
    ids = np.repeat(layout.ravel(), 2)
    group = ids // 4
    row = np.arange(64)
    z = (row[:, None] + 1) * np.arange(1, 14)

    def encode(v):
        u = v / np.linalg.norm(v, axis=1, keepdims=True)
        r = np.eye(v.shape[1])[ids % v.shape[1]] * (-1.0) ** row[:, None]
        return np.column_stack((u, r, np.ones(64))).astype(np.float32)

    raw = {
        "x": encode(np.sin(z / 9) + np.cos(z / 5)),
        "z": encode(np.cos(z / 7) - np.sin(z / 3)),
        "pre": np.cos(z / 8).astype(np.float32),
        "norm": np.linspace(6, 12, 64, dtype=np.float32),
        "base": np.sin(row * 2).astype(np.float32),
    }
    basis = np.stack(
        [
            np.linalg.svd(raw["pre"][group != k].astype(float), full_matrices=False)[2][
                :4
            ]
            for k in range(8)
        ]
    )
    y = np.where(ids // 2 % 2 == group % 2, row % 2 == group // 2 % 2, group >= 4)
    return raw, y, layout, {"basis": basis}


class SwitchFeatures(unittest.TestCase):
    def setUp(self):
        raw, _, self.layout, _ = synthetic()
        self.u = raw["x"][:, :13].astype(float)
        self.ids = self.layout.ravel()
        self.fold = 3

    def test_language_center_and_source_reversal(self):
        u = self.u
        swap = np.arange(64) ^ 1
        for centered in (False, True):
            result = features(u, self.layout, self.fold, centered)
            self.assertEqual(result.shape, (64, 27))
            np.testing.assert_array_equal(result[:, :13], u)
            np.testing.assert_array_equal(result[:, -1], 1)
            for j, pair in enumerate(self.ids):
                d = u[2 * j] - u[2 * j + 1]
                if centered:
                    fit = [
                        u[2 * k] - u[2 * k + 1]
                        for k, idx in enumerate(self.ids)
                        if idx // 4 != self.fold and idx % 2 == pair % 2
                    ]
                    self.assertEqual(len(fit), 14)
                    d = d - np.mean(fit, axis=0)
                direction = d / np.linalg.norm(d)
                np.testing.assert_allclose(
                    result[2 * j, 13:-1], direction, rtol=0, atol=1e-12
                )
                np.testing.assert_allclose(
                    result[2 * j + 1, 13:-1], -direction, rtol=0, atol=1e-12
                )
            reverse = features(u[swap], self.layout, self.fold, centered)
            np.testing.assert_allclose(reverse, result[swap], rtol=0, atol=1e-12)

    def test_holdout_and_other_language_are_excluded(self):
        held = self.ids // 4 == self.fold
        other = self.ids % 2 == 1
        reference = features(self.u, self.layout, self.fold, True)
        for change in (held, other):
            rows = np.repeat(change, 2)
            x = self.u.copy()
            x[rows] *= -1
            changed = features(x, self.layout, self.fold, True)
            np.testing.assert_array_equal(changed[~rows], reference[~rows])
            self.assertFalse(np.allclose(changed[rows, 13:-1], reference[rows, 13:-1]))

    def test_reject_zero_direction_before_or_after_centering(self):
        x = self.u.copy()
        x[0] = x[1] = np.eye(13)[0]
        x[1, 1] = 1e-12
        with self.assertRaises(ValueError):
            features(x, self.layout, self.fold, False)
        x[1, 1] = 2e-12
        self.assertTrue(np.isfinite(features(x, self.layout, self.fold, False)).all())
        # Distinct states, but every pair has exactly the same difference.
        x[::2] = np.eye(13)[0]
        x[1::2] = np.eye(13)[1]
        with self.assertRaises(ValueError):
            features(x, self.layout, self.fold, True)

    def test_invalid_panel_and_fold(self):
        duplicate = self.layout.copy()
        duplicate[0, 0] = duplicate[0, 1]
        for u, layout, fold in (
            (self.u, duplicate, 3),
            (self.u, self.layout, 8),
            (self.u[:-1], self.layout, 2),
            (np.full_like(self.u, np.nan), self.layout, 1),
        ):
            with self.assertRaises(ValueError):
                features(u, layout, fold, True)


class SwitchFits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw, cls.y, cls.layout, cls.prior = synthetic()
        cls.arrays = predict(cls.raw, cls.y, cls.layout, cls.prior)

    def test_shapes_padding_and_audit(self):
        for key, shape in (
            ("scores", (3, 2, 3, 64)),
            ("scale", (3, 2, 3, 64)),
            ("coef", (8, 3, 2, 56, 4)),
            ("normal", (8, 3, 2, 56, 4)),
            ("iterations", (8, 3, 2)),
        ):
            actual = self.arrays[key]
            self.assertEqual(actual.shape, shape)
            self.assertEqual(
                actual.dtype, np.int64 if key == "iterations" else np.float64
            )
            self.assertTrue(np.isfinite(actual).all())
        for key in ("coef", "normal"):
            np.testing.assert_array_equal(self.arrays[key][:, :2, :, :, 1:], 0)
        self.assertTrue((self.arrays["iterations"] > 0).all())
        scale = self.arrays["scale"]
        self.assertTrue(((scale > 0) & (scale <= 1)).all())
        self.assertTrue((scale < 1).any())
        self.assertTrue(
            verify(self.raw, self.y, self.layout, self.prior, self.arrays)["reproduced"]
        )

    def test_omitted_labels_cannot_affect_fit_or_held_predictions(self):
        fold = 5
        held = np.repeat(self.layout.ravel() // 4 == fold, 2)
        changed = self.y.copy()
        changed[held] = ~changed[held]
        other = predict(self.raw, changed, self.layout, self.prior)
        for key in ("coef", "normal", "iterations"):
            np.testing.assert_array_equal(other[key][fold], self.arrays[key][fold])
        for key in ("scores", "scale"):
            np.testing.assert_array_equal(
                other[key][..., held], self.arrays[key][..., held]
            )
        self.assertFalse(
            np.allclose(other["scores"][..., ~held], self.arrays["scores"][..., ~held])
        )

    def test_own_zero_and_negated_share_one_fitted_map(self):
        fold = 2
        train = np.repeat(self.layout.ravel() // 4 != fold, 2)
        jac = self.raw["pre"].astype(float)
        frame = self.prior["basis"][fold]
        sigma = np.linalg.norm(jac[train] @ frame.T) / np.sqrt(56)
        radius = 0.05 * sigma * self.raw["norm"][~train].astype(float)
        for path, mode in np.ndindex(3, 2):
            u = self.raw["z" if path == 1 else "x"][:, :13].astype(float)
            x = features(u, self.layout, fold, bool(mode))
            w = x[train].T @ self.arrays["coef"][fold, path, mode]
            for index, gain in enumerate((1, 0, -1)):
                query = x[~train].copy()
                query[:, 13:-1] *= gain
                step = query @ w
                scale = radius / np.maximum(radius, np.linalg.norm(step, axis=1))
                used = step * scale[:, None]
                delta = (
                    ((used @ frame) * jac[~train]).sum(1) / sigma
                    if path == 2
                    else used[:, 0]
                )
                expected = self.raw["base"][~train] + delta
                for key, want in (("scores", expected), ("scale", scale)):
                    np.testing.assert_allclose(
                        self.arrays[key][path, mode, index, ~train],
                        want,
                        atol=1e-10,
                        rtol=0,
                    )

    def test_reject_tampered_predictions_and_fits(self):
        for key, index in (
            ("scores", (2, 1, 2, 7)),
            ("scale", (1, 0, 0, 6)),
            ("coef", (0, 2, 1, 0, 2)),
            ("normal", (0, 2, 1, 0, 0)),
        ):
            altered = self.arrays[key].copy()
            altered[index] += 0.1
            with (
                self.subTest(key=key),
                self.assertRaises((ValueError, AssertionError, ArithmeticError)),
            ):
                verify(
                    self.raw,
                    self.y,
                    self.layout,
                    self.prior,
                    {**self.arrays, key: altered},
                )
