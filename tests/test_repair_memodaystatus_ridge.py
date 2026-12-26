"""Independent primal checks of policy and representation ridge predictions."""

import unittest

import numpy as np
import rtm_repair_memodaystatus_ridge as ridge


def primal(x, y):
    """Fit intercept and regularized slopes jointly using augmented least squares."""
    design = np.column_stack((np.ones(len(x)), x))
    d = x.shape[1]
    penalty = np.column_stack((np.zeros(d), np.eye(d)))
    target = np.vstack((y, np.zeros((d, 2))))
    results = []
    for strength in (1.0, 0.01):
        a = np.vstack((design[:128], np.sqrt(strength) * penalty))
        coef = np.linalg.lstsq(a, target, rcond=None)[0]
        results.append(design[128:] @ coef)
    return np.stack(results)


class RidgeTest(unittest.TestCase):
    def setUp(self):
        self.y = np.tile([[1, 0], [-1, 0], [0, 1], [0, -1]], (32, 1))

    def test_text_primal_and_unseen_norm(self):
        train = ["  ß   Y!", "X  X x", " 너\n나.", "나 가?"] * 32
        test = [
            "SS y!",
            "X x X",
            "너  나?",
            "나 가!",
            "SS y!!§",
            " X",
            "나",
            "test!",
        ] * 32
        notices = ["ss y!", "x x x", "너 나.", "나 가?"] * 32 + [
            "ss y!",
            "x x x",
            "너 나?",
            "나 가!",
            "ss y!!§",
            "x",
            "나",
            "test!",
        ] * 32
        # Include test-only columns and count overlapping runs independently.
        padded = [f" {s} " for s in notices]
        grams = sorted(
            {
                s[i:j]
                for s in padded
                for i in range(len(s))
                for j in range(i + 2, min(len(s), i + 4) + 1)
            }
        )
        features = np.array(
            [
                [sum(s.startswith(g, i) for i in range(len(s))) for g in grams]
                for s in padded
            ],
            dtype=float,
        )
        features /= np.sqrt((features**2).sum(1, keepdims=True))
        predicted = ridge.text(np.array(train), test, self.y)
        self.assertEqual(predicted.shape, (2, 256, 2))
        self.assertEqual(predicted.dtype, np.float64)
        np.testing.assert_allclose(
            predicted, primal(features, self.y), atol=2e-11, rtol=1e-10
        )

    def test_hidden_primal_and_zero_vectors(self):
        rng = np.random.default_rng(19)
        x = rng.normal(size=(2, 384, 5)).astype(np.float32)
        x[1, :129] = 2
        x[0, 128:] += 20
        copy = x.copy()
        layers = []
        for layer in x.astype(float):
            values = layer - np.sum(layer[:128], axis=0) / 128
            layers.append(
                [
                    row / np.sqrt(2 * row.dot(row)) if row.any() else row
                    for row in values
                ]
            )
        expected = primal(np.hstack(layers), self.y)
        got = ridge.hidden(x[:, :128], x[:, 128:], self.y)
        np.testing.assert_array_equal(x, copy)
        np.testing.assert_allclose(got, expected, atol=2e-11, rtol=1e-10)

    def test_intercept_and_no_test_leakage(self):
        y = np.tile([[0, -1]], (128, 1))
        output = ridge.text(["a"] * 128, ["word"] * 256, y)
        np.testing.assert_array_equal(output, np.tile([[0, -1]], (2, 256, 1)))
        rng = np.random.default_rng(4)
        x = rng.standard_normal((2, 128, 3))
        z = rng.standard_normal((2, 256, 3))
        pred = ridge.hidden(x, z, self.y)
        z[:, 1:] = 999
        np.testing.assert_allclose(
            pred[:, 0], ridge.hidden(x, z, self.y)[:, 0], atol=1e-12
        )
        self.assertGreater(np.max(abs(pred[0] - pred[1])), 1e-7)

    def test_invalid_inputs(self):
        x = np.zeros((2, 128, 3))
        z = np.zeros((2, 256, 3))
        for bad in (x.astype(int), x[:1], x[:, :127], x + np.nan, x[:, :, :0]):
            with self.assertRaises(ValueError):
                ridge.hidden(bad, z, self.y)
        for bad in (z[:, :, :2], z + np.inf, z[:, 1:], z.astype(complex)):
            with self.assertRaises(ValueError):
                ridge.hidden(x, bad, self.y)
        for bad in (self.y[:, 0], self.y[:127], self.y + np.inf, self.y.astype(bool)):
            with self.assertRaises(ValueError):
                ridge.hidden(x, z, bad)
        for bad in (
            [" "] * 128,
            [""] * 128,
            ["ok"] * 127,
            ["word"] * 127 + [1],
            "text",
        ):
            with self.assertRaises(ValueError):
                ridge.text(bad, ["ok"] * 256, self.y)
