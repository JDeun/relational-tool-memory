"""Synthetic role-direction, distance and second-order classifier checks."""

import unittest

import numpy as np
from rtm_repair_memotimecross_replay import replay


def _panel():
    rng = np.random.default_rng(31409)
    x = {
        name + "Mean": rng.normal(size=(512, 2, 5)).astype(np.float32)
        for name in ("train", "matched", "test")
    }
    for name in ("trainQuery", "testQuery"):
        x[name] = rng.normal(size=(512, 5)).astype(np.float32)
    plan = {"labels": rng.choice([-1, 1], size=(512, 2))}
    fitted = {"directions": rng.normal(size=(5, 2))}
    return x, plan, fitted


def _ridge(train, target, test):
    matrix = train.T @ train + 0.01 * np.eye(train.shape[1])
    return test @ np.linalg.solve(matrix, train.T @ target)


class TimeCrossReplayTest(unittest.TestCase):
    def test_primal_and_explicit_outer_product(self):
        x, plan, fitted = _panel()
        result = replay(x, plan, fitted)
        self.assertEqual(set(result), {"roles", "cosine", "threshold", "quadratic"})

        def contrast(name):
            a, b = x[name + "Mean"].astype(float).swapaxes(0, 1)
            return (
                a / np.linalg.norm(a, axis=1)[:, None]
                - b / np.linalg.norm(b, axis=1)[:, None]
            )

        def square(a):
            return np.einsum("ni,nj->nij", a, a).reshape(len(a), -1)

        train, matched, test = map(contrast, ("train", "matched", "test"))
        y = plan["labels"]
        expected = [
            _ridge(train, y, test),
            _ridge(matched, y, test),
            test @ fitted["directions"],
        ]
        np.testing.assert_allclose(
            result["roles"], np.stack(expected, axis=1), atol=1e-10, rtol=0
        )
        np.testing.assert_allclose(
            result["quadratic"],
            _ridge(square(train), y.prod(axis=1), square(test)),
            atol=1e-10,
            rtol=0,
        )

    def test_query_threshold_uses_only_normalized_train_vectors(self):
        x, plan, fitted = _panel()
        x["trainQuery"][:] = [2, 0, 0, 0, 0]
        x["trainQuery"][::2] = [0, 8, 0, 0, 0]
        x["testQuery"][:] = [-1, -1, 0, 0, 0]
        z = replay(x, plan, fitted)
        self.assertEqual(z["threshold"].shape, ())
        self.assertAlmostEqual(float(z["threshold"]), np.sqrt(2) - 1)
        np.testing.assert_allclose(z["cosine"], -np.ones(512), atol=1e-12)
        x["testQuery"].fill(0)
        other = replay(x, plan, fitted)
        np.testing.assert_array_equal(other["cosine"], 0)
        for key in ("roles", "quadratic", "threshold"):
            np.testing.assert_array_equal(z[key], other[key])

    def test_clause_swap_and_matched_training_isolation(self):
        x, plan, fitted = _panel()
        z = replay(x, plan, fitted)
        x["testMean"] = x["testMean"][:, ::-1]
        x["matchedMean"] = x["matchedMean"][:, ::-1]
        other = replay(x, plan, fitted)
        np.testing.assert_allclose(
            other["roles"], z["roles"] * np.array([[-1], [1], [-1]])
        )
        np.testing.assert_allclose(other["quadratic"], z["quadratic"])

    def test_invalid_shape_labels_and_nonfinite_data(self):
        x, plan, fitted = _panel()
        for name, bad in (
            ("matchedMean", x["matchedMean"][:-1]),
            ("testQuery", x["testQuery"] + np.nan),
            ("trainMean", x["trainMean"][:, :, :-1]),
        ):
            with self.assertRaises(ValueError):
                replay({**x, name: bad}, plan, fitted)
        with self.assertRaises(ValueError):
            replay(x, {"labels": plan["labels"] * 0}, fitted)
        with self.assertRaises(ValueError):
            replay(x, plan, {"directions": np.zeros((5, 1))})
