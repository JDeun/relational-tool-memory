"""Synthetic tests of the R8302 factor and representation controls."""

import unittest

import numpy as np
from rtm_repair_memobindablate_methods import ablate


def fixture():
    rng = np.random.default_rng(308)

    def captures():
        return {
            k: rng.normal(size=(512, 2, 5)).astype(np.float32) for k in ("Mean", "End")
        }

    labels = rng.choice([-1, 1], size=(512, 2))
    return (
        captures(),
        labels,
        captures(),
        rng.permutation(512) % 2,
        rng.permutation(512) % 2,
    )


def primal(train, target, test):
    weight = np.linalg.solve(
        train.T @ train + 0.01 * np.eye(train.shape[1]), train.T @ target
    )
    return test @ weight


class TestBindAblate(unittest.TestCase):
    def test_independent_primal_and_outer_product_features(self):
        train, labels, test, src, dest = fixture()
        result = ablate(train, labels, test, src, dest)

        def vectors(rows):
            a, b = np.swapaxes(rows.astype(float), 0, 1)
            return (
                a / np.linalg.norm(a, axis=1)[:, None]
                - b / np.linalg.norm(b, axis=1)[:, None]
            )

        def square(diff):
            return np.array([np.outer(row, row).ravel() for row in diff])

        x, q = vectors(train["Mean"]), vectors(test["Mean"])
        y = labels.prod(axis=1)
        split = np.empty((512, 2))
        for j in (0, 1):
            split[dest == j] = primal(x[src == j], labels[src == j], q[dest == j])
        expected = {
            "end": primal(vectors(train["End"]), labels, vectors(test["End"])),
            "linear": primal(x, y, q),
            "quadratic": primal(square(x), y, square(q)),
            "separate": split,
        }
        self.assertEqual(set(result), set(expected))
        for key, want in expected.items():
            self.assertEqual(result[key].dtype, np.float64)
            np.testing.assert_allclose(result[key], want, atol=1e-10, rtol=0)

    def test_swapping_and_rescaling_clauses(self):
        train, labels, test, src, dest = fixture()
        original = ablate(train, labels, test, src, dest)
        for x in test.values():
            x[:, 0] *= 4
            x[:, 1] *= 0.125
            x[::2] = x[::2, ::-1].copy()
        changed = ablate(train, labels, test, src, dest)
        for key, values in original.items():
            if key != "quadratic":
                values[::2] *= -1
            np.testing.assert_allclose(changed[key], values, atol=1e-12, rtol=0)

    def test_crossed_labels_from_clause_features(self):
        # The target permission depends on the product of two signs. Linear
        # factor classifiers can each be perfect while their product is even.
        labels = np.tile([[1, 1], [1, -1], [-1, 1], [-1, -1]], (128, 1))
        vectors = np.stack((labels, -labels), axis=1).astype(np.float32)
        rows = {"Mean": vectors, "End": vectors}
        lang = np.arange(512) // 256
        result = ablate(rows, labels, rows, lang, lang)
        for key in ("end", "separate"):
            np.testing.assert_array_equal(np.sign(result[key]), labels)
        np.testing.assert_array_equal(np.sign(result["quadratic"]), labels.prod(axis=1))
        np.testing.assert_allclose(result["linear"], 0, atol=1e-9)

    def test_language_and_feature_isolation(self):
        train, labels, test, src, dest = fixture()
        original = ablate(train, labels, test, src, dest)
        labels[src == 0] *= -1
        test["End"] *= -1
        changed = ablate(train, labels, test, src, dest)
        for key in ("linear", "quadratic"):
            np.testing.assert_array_equal(original[key], changed[key])
        for j, sign in enumerate((-1, 1)):
            np.testing.assert_allclose(
                original["separate"][dest == j] * sign,
                changed["separate"][dest == j],
                rtol=0,
                atol=1e-12,
            )

    def test_invalid_inputs(self):
        train, labels, test, src, dest = fixture()
        for i, bad in (
            (0, dict(train, End=train["End"][:, :1])),
            (0, dict(train, Mean=np.zeros((512, 2, 5)))),
            (1, labels[:511]),
            (1, labels.astype(float)),
            (1, labels * 0),
            (2, dict(test, Mean=np.full((512, 2, 5), np.nan))),
            (2, dict(test, End=test["End"][:, :, :4])),
            (3, np.zeros_like(src)),
            (4, dest + 1),
            (4, dest[:-1]),
        ):
            args = [train, labels, test, src, dest]
            args[i] = bad
            with self.subTest(index=i), self.assertRaises(ValueError):
                ablate(*args)
