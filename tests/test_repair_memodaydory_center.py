"""Synthetic tests for fold-local centering and the paired error decomposition."""

import unittest

import numpy as np
import rtm_repair_memodaydory_center as center
import rtm_repair_memodaydory_weight as weight


class CenteringTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4887)
        self.d = 11

        def vectors(n):
            a = rng.normal(size=(2, n, self.d))
            return a / np.linalg.norm(a, axis=-1, keepdims=True)

        def features():
            u, r = vectors(16), vectors(8)
            signed = np.stack([r, -r], axis=2).reshape(u.shape)
            return np.concatenate([u, signed, np.ones((2, 16, 1))], axis=-1).astype(
                np.float32
            )

        self.train = {
            "x": features(),
            "z": features(),
            "pre": rng.normal(size=(2, 16, self.d)).astype(np.float32),
            "base": rng.normal(size=(2, 16)).astype(np.float32),
        }
        self.x = self.train["x"][0].astype(np.float64)
        self.y = np.tile(np.array([0, 1, 1, 1, 1, 0, 0, 0], dtype=np.float32), 2)
        self.use = np.arange(16) // 4 != 2

    def test_training_mean_and_untouched_relation(self):
        x, d = self.x.copy(), self.d
        centered = x[:, :d] - x[self.use, :d].mean(axis=0)
        altered = x.copy()
        altered[~self.use, :d] = np.eye(d)[0]
        for mode in ("plain", "shift", "row", "pair"):
            actual = center.transform(x, self.use, mode)
            np.testing.assert_array_equal(actual[:, d:], self.x[:, d:])
            other = center.transform(altered, self.use, mode)
            np.testing.assert_array_equal(actual[self.use], other[self.use])
            if mode == "plain":
                np.testing.assert_array_equal(actual, self.x)
            elif mode == "shift":
                np.testing.assert_allclose(actual[:, :d], centered, atol=1e-14, rtol=0)
            elif mode == "row":
                expected = np.array([r / np.linalg.norm(r) for r in centered])
                np.testing.assert_allclose(actual[:, :d], expected, atol=1e-14, rtol=0)
            else:
                for i in range(0, 16, 2):
                    a, b = actual[i : i + 2, :d]
                    midpoint = centered[i : i + 2].mean(axis=0)
                    np.testing.assert_allclose(
                        (a + b) / 2,
                        midpoint / np.linalg.norm(midpoint),
                        atol=1e-14,
                        rtol=0,
                    )
                    np.testing.assert_allclose(
                        a - b, x[i, :d] - x[i + 1, :d], atol=1e-14, rtol=0
                    )
        np.testing.assert_array_equal(x, self.x)

    def test_zero_and_subfloor_centered_vectors(self):
        x = self.x.copy()
        x[:, : self.d] = 0
        x[:, 0] = 1
        x[8:10, 1] = 1e-13
        for mode in ("row", "pair"):
            result = center.transform(x, self.use, mode)
            expected = np.zeros((16, self.d))
            expected[8:10, 1] = 0.1
            np.testing.assert_allclose(
                result[:, : self.d], expected, atol=1e-14, rtol=0
            )

    def test_swapping_pair_orientation(self):
        idx = np.arange(16) ^ 1
        forward = center.transform(self.x, self.use, "pair")
        backward = center.transform(self.x[idx], self.use, "pair")
        np.testing.assert_allclose(backward, forward[idx], atol=1e-14, rtol=0)
        train = {key: a[:, idx] for key, a in self.train.items()}
        actual = center.predict(train, self.y[idx])
        expected = center.predict(self.train, self.y)
        np.testing.assert_allclose(actual, expected[..., idx], rtol=1e-6, atol=1e-6)

    def test_fold_against_primal_ridge(self):
        scores = center.predict(self.train, self.y)
        use = self.use
        for loop, path in np.ndindex(2, 3):
            base = self.train["base"][loop].astype(np.float64)
            residual = 4 * self.y[use] - 2 - base[use]
            jac = self.train["pre"][loop].astype(np.float64)
            features = self.train["z" if path == 1 else "x"][loop]
            direction = np.ones((16, 1))
            if path == 2:
                _, _, vt = np.linalg.svd(jac[use], full_matrices=False)
                direction = jac @ vt[:4].T
            penalty = 0.1 * (direction[use] ** 2).sum(1).mean()
            for j, mode in enumerate(("plain", "shift", "row", "pair")):
                x = center.transform(features, use, mode)
                design = (x[:, :, None] * direction[:, None, :]).reshape(16, -1)
                fit = design[use]
                coef = np.linalg.solve(
                    fit.T @ fit + penalty * np.eye(fit.shape[1]), fit.T @ residual
                )
                expected = base[~use] + design[~use] @ coef
                np.testing.assert_allclose(
                    scores[loop, path, j, ~use], expected, rtol=1e-6, atol=1e-6
                )

    def test_plain_control_and_omitted_labels(self):
        scores = center.predict(self.train, self.y)
        self.assertEqual(scores.shape, (2, 3, 4, 16))
        self.assertEqual(scores.dtype, np.float64)
        self.assertTrue(np.isfinite(scores).all())
        control = weight.predict(self.train, self.y)
        np.testing.assert_array_equal(scores[:, :, 0], control[:, :, 0])
        for context in range(4):
            omit = np.arange(16) // 4 == context
            labels = self.y.copy()
            labels[omit] = 1 - labels[omit]
            changed = center.predict(self.train, labels)
            np.testing.assert_array_equal(changed[..., omit], scores[..., omit])
            self.assertFalse(np.allclose(changed[..., ~omit], scores[..., ~omit]))

    def test_decomposition_and_split_counts(self):
        target = 4 * self.y.astype(np.float64) - 2
        rng = np.random.default_rng(253)
        scores = rng.normal(size=(2, 3, 4, 16))
        scores[0, 0, 0] = target
        scores[0, 0, 1] = target + 3
        scores[0, 0, 2] = target + np.tile([3, -3], 8)
        report = center.evaluate(scores, self.y)
        error = scores - target
        common = error.reshape(2, 3, 4, 8, 2).mean(-1)
        contrast = error[..., ::2] - common
        correct = (scores > 0) == self.y
        same = np.repeat(self.y[::2] == self.y[1::2], 2)
        for key, expected in (
            ("mse", (error**2).mean(-1)),
            ("common", (common**2).mean(-1)),
            ("contrast", (contrast**2).mean(-1)),
            ("hits", correct.sum(-1)),
            ("invariant", correct[..., same].sum(-1)),
            ("conflict", correct[..., ~same].sum(-1)),
        ):
            self.assertIsInstance(report[key], list)
            np.testing.assert_allclose(report[key], expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            np.add(report["common"], report["contrast"]),
            report["mse"],
            rtol=0,
            atol=1e-12,
        )
