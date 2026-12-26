"""Synthetic pre-write queries for the independent ridge and cosine gates."""

import unittest

import numpy as np
from rtm_repair_memorevoke_gate import fit


def fixture():
    rng = np.random.default_rng(818)
    labels = rng.permutation(256).astype(np.uint8) % 2
    rows = rng.normal(size=(632, 13))
    rows[:, 0] += 2
    rows[:256, 1] += labels
    return rows[:256], labels, rows[256:512], rows[512:]


class TestRevokeGate(unittest.TestCase):
    def test_primal_and_cosine_controls(self):
        train, labels, test, general = fixture()
        train = train.astype(np.float32)
        result = fit(train, labels, test, general)
        rows = np.vstack((train, test, general))
        rows /= np.linalg.norm(rows, axis=1, keepdims=True)
        x, query = rows[:256], rows[256:]
        mean = x.mean(axis=0)
        z = x - mean
        primal = np.linalg.solve(
            z.T @ z + np.eye(13) / 100,
            z.T @ np.where(labels, 1, -1),
        )
        enabled = x[labels == 1]
        ref = enabled.sum(axis=0)
        ref /= np.linalg.norm(ref)
        minimum = (enabled @ ref).min()
        expected = np.column_stack(((query - mean) @ primal, query @ ref - minimum))
        self.assertEqual(set(result), {"scores", "allow", "threshold", "direction"})
        for key, shape in (
            ("scores", (376, 2)),
            ("allow", (376, 2)),
            ("threshold", ()),
            ("direction", (13,)),
        ):
            self.assertEqual(result[key].shape, shape)
            self.assertEqual(
                result[key].dtype, np.bool_ if key == "allow" else np.float64
            )
        np.testing.assert_allclose(result["direction"], primal, atol=1e-11, rtol=0)
        np.testing.assert_allclose(result["scores"], expected, atol=1e-11, rtol=0)
        self.assertAlmostEqual(result["threshold"].item(), minimum, places=14)
        np.testing.assert_array_equal(result["allow"], expected > 0)

    def test_no_queries_in_fit_or_other_queries(self):
        train, labels, test, general = fixture()
        first = fit(train, labels, test, general)
        test[93] *= -1
        general[7] *= -1
        second = fit(train, labels, test, general)
        for key in ("threshold", "direction"):
            np.testing.assert_array_equal(first[key], second[key])
        same = np.ones(376, bool)
        same[[93, 256 + 7]] = False
        for key in ("scores", "allow"):
            np.testing.assert_array_equal(first[key][same], second[key][same])
        self.assertTrue((first["scores"][~same] != second["scores"][~same]).all())

    def test_scaling_and_reordered_training_rows(self):
        train, labels, test, general = fixture()
        original = fit(train, labels, test, general)
        rng = np.random.default_rng(29)
        ids = rng.permutation(256)
        new = fit(
            train[ids] * np.geomspace(1e-270, 1e270, 256)[:, None],
            labels[ids],
            test * 1e-200,
            general * 1e200,
        )
        for key in ("threshold", "scores", "direction"):
            np.testing.assert_allclose(original[key], new[key], atol=1e-11, rtol=0)
        np.testing.assert_array_equal(original["allow"], new["allow"])

    def test_zero_ridge_strict_and_cosine_inclusive(self):
        x = np.tile([1.0, 0.0], (256, 1))
        out = fit(x, np.arange(256) % 2, x, -x[:120])
        np.testing.assert_array_equal(out["scores"][:256], 0)
        np.testing.assert_array_equal(out["allow"][:, 0], False)
        np.testing.assert_array_equal(out["allow"][:, 1], np.arange(376) < 256)

    def test_reject_invalid_inputs(self):
        train, labels, test, general = fixture()
        for index, bad in (
            (0, train[:255]),
            (0, train.ravel()),
            (0, train[:, :0]),
            (1, labels.astype(float)),
            (1, labels.reshape(-1, 1)),
            (1, labels + 1),
            (1, np.zeros(256, int)),
            (2, test.astype(int)),
            (2, test[:, :-1]),
            (3, general[:-1]),
        ):
            args = list(fixture())
            args[index] = bad
            with self.subTest(index=index), self.assertRaises(ValueError):
                fit(*args)
        for index in (0, 2, 3):
            for value in (np.nan, np.inf, 0):
                args = list(fixture())
                args[index][5] = value
                with (
                    self.subTest(index=index, value=value),
                    self.assertRaises(ValueError),
                ):
                    fit(*args)
        x = np.tile([1.0, 0.0], (256, 1))
        x[:64] *= -1
        with self.assertRaises(ValueError):
            fit(x, (np.arange(256) < 128).astype(int), x, x[:120])
