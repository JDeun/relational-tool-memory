"""Synthetic checks of the implicit question by relation feature map."""

import unittest

import numpy as np
from rtm_repair_memodaydory_cross import evaluate, kernels, predict
from rtm_repair_memodaydory_crosscheck import check


def synthetic():
    rng = np.random.default_rng(73429)
    d = 13

    def unit(n):
        rows = rng.normal(size=(n, d))
        return rows / np.linalg.norm(rows, axis=1, keepdims=True)

    def features():
        relation = unit(32)
        r = np.stack((relation, -relation), axis=1).reshape(64, d)
        return np.column_stack((unit(64), r, np.ones(64))).astype(np.float32)

    raw = {
        "x": features(),
        "z": features(),
        "base": rng.normal(size=64).astype(np.float32),
        "pre": rng.normal(size=(64, d)).astype(np.float32),
        "norm": np.tile(np.array([0.125, 128], np.float32), 32),
    }
    # Each context contains both conflict directions and both invariant answers.
    order = rng.permutation(32)
    group = np.repeat(order // 4, 2)
    pairs = np.array([[0, 1], [1, 0], [0, 0], [1, 1]], dtype=np.float32)
    return raw, pairs[order % 4].ravel(), group


class CrossKernel(unittest.TestCase):
    def setUp(self):
        self.raw, self.y, self.group = synthetic()
        self.use = self.group != 5

    def test_explicit_outer_product(self):
        for key in ("x", "z"):
            x = self.raw[key]
            before = x.copy()
            actual = kernels(x, self.use)
            self.assertEqual(actual.shape, (3, 64, 64))
            self.assertEqual(actual.dtype, np.float64)
            u, r = np.hsplit(before[:, :-1].astype(np.float64), 2)
            center = u[self.use].mean(0)
            products = []
            for i in range(len(u)):
                q = (u[i] + u[i ^ 1]) / 2 - center
                products.append(np.outer(q / np.linalg.norm(q), r[i]).ravel())
            common = np.column_stack((u, np.ones(64)))
            mixed = np.column_stack(
                (common, r / np.sqrt(2), np.stack(products) / np.sqrt(2))
            )
            for observed, expanded in zip(
                actual, (before.astype(float), mixed, common), strict=True
            ):
                np.testing.assert_allclose(
                    observed, expanded @ expanded.T, atol=1e-12, rtol=0
                )
            np.testing.assert_allclose(
                np.diag(actual[0]), np.diag(actual[1]), atol=1e-12, rtol=0
            )
            np.testing.assert_array_equal(x, before)

    def test_swap_and_antisymmetry(self):
        swap = np.arange(64) ^ 1
        for key in ("x", "z"):
            x = self.raw[key]
            gram = kernels(x, self.use)
            reverse = kernels(x[swap], self.use)
            np.testing.assert_allclose(
                reverse, gram[:, swap][:, :, swap], atol=1e-12, rtol=0
            )
            # Subtract the intercept and answer-state Gram. Only the relation
            # component must change sign when a single source index is swapped.
            relation = gram[:2] - gram[2]
            np.testing.assert_allclose(relation[:, swap], -relation, atol=1e-12, rtol=0)

    def test_fold_local_mean(self):
        x = self.raw["x"]
        changed = x.copy()
        changed[~self.use, :13] *= -1
        first, second = (kernels(t, self.use) for t in (x, changed))
        np.testing.assert_array_equal(
            first[:, self.use][:, :, self.use], second[:, self.use][:, :, self.use]
        )
        self.assertFalse(np.allclose(first[1, ~self.use], second[1, ~self.use]))

    def test_zero_question_or_broken_fold(self):
        x = self.raw["x"].copy()
        x[:, :13] = 0
        x[:, 0] = 1
        with self.assertRaises(ValueError):
            kernels(x, self.use)
        split = self.use.copy()
        split[np.flatnonzero(self.use)[0]] = False
        split[np.flatnonzero(~self.use)[0]] = True
        with self.assertRaises(ValueError):
            kernels(self.raw["z"], split)
        with self.assertRaises(ValueError):
            kernels(self.raw["x"], self.use[:-1])

    def test_held_labels_have_no_effect(self):
        original = predict(self.raw, self.y, self.group)
        for ctx in range(8):
            held = self.group == ctx
            y = self.y.copy()
            y[held] = 1 - y[held]
            changed = predict(self.raw, y, self.group)
            for key in ("scores", "norm", "scale"):
                np.testing.assert_array_equal(
                    original[key][..., held], changed[key][..., held]
                )
            self.assertFalse(
                np.allclose(
                    original["scores"][..., ~held], changed["scores"][..., ~held]
                )
            )

    def test_capped_tangent_and_independent_audit(self):
        arrays = predict(self.raw, self.y, self.group)
        for key in ("scores", "norm", "scale"):
            self.assertEqual(arrays[key].shape, (3, 3, 64))
            self.assertTrue(np.isfinite(arrays[key]).all())
        norm, scale = arrays["norm"][2], arrays["scale"][2]
        np.testing.assert_array_equal(arrays["norm"][:2], 0)
        np.testing.assert_array_equal(arrays["scale"][:2], 1)
        self.assertTrue((norm >= 0).all())
        self.assertTrue((scale < 1).any())
        self.assertTrue((scale == 1).any())
        np.testing.assert_allclose(
            norm * scale,
            np.minimum(norm, 0.05 * self.raw["norm"].astype(float)),
            rtol=1e-10,
            atol=1e-12,
        )
        args = self.raw, self.y, self.group
        self.assertTrue(check(*args, arrays)["reproduced"])
        for key, path in (
            ("scores", 0),
            ("scores", 1),
            ("scores", 2),
            ("norm", 2),
            ("scale", 2),
        ):
            corrupted = arrays[key].copy()
            corrupted[path, 1, 9] += 0.1
            with (
                self.subTest(key=key, path=path),
                self.assertRaises((ValueError, AssertionError)),
            ):
                check(*args, {**arrays, key: corrupted})

    def test_screen_checks_both_types_and_margin_loss(self):
        sign = 2 * self.y.astype(float) - 1
        different = self.y[::2] != self.y[1::2]
        varying = 2 * np.flatnonzero(different)
        stable = 2 * np.flatnonzero(~different)
        scores = np.tile(2 * sign, (3, 3, 1))
        scores[:, :, varying[:2]] *= -1
        scores[2, 1] = 2 * sign

        def report():
            arrays = {"scores": scores, "scale": np.ones_like(scores)}
            return evaluate(-sign, self.y, arrays)

        excellent = report()
        self.assertTrue(excellent["screen"])
        self.assertTrue(excellent["aboveAllDirect"])
        self.assertEqual(excellent["conflictBoth"][2], [14, 16, 14])
        self.assertEqual(excellent["invariantBoth"][2], [16, 16, 16])
        scores[2, 0, varying[2]] *= -1
        scores[2, 1, stable[0]] *= -1
        # Net +2 still fails because a formerly correct invariant item was lost.
        self.assertFalse(report()["screen"])
        scores[2, 1] = sign / 4
        # Perfect signs alone do not compensate for an increased shortfall.
        self.assertFalse(report()["screen"])
