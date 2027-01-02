"""Synthetic role, scope, reversal and rank-deficiency tests."""

import unittest

import numpy as np
from rtm_repair_memobindroles_replay import replay


def _fixture():
    rng = np.random.default_rng(98234)

    def sample(n):
        return rng.normal(size=(n, 7)).astype(np.float32)

    def inputs():
        return {
            "Mean": sample(1024).reshape(512, 2, 7),
            "Query": sample(512) + np.float32(2),
        }

    labels = rng.choice([-1, 1], size=(512, 2))
    return inputs(), labels, inputs(), sample(120)


class BindReplayTest(unittest.TestCase):
    def test_independent_normal_equations(self):
        train, labels, test, ordinary = _fixture()
        result = replay(train, labels, test, ordinary)

        def normalize(a):
            rows = a.astype(float)
            return rows / np.linalg.norm(rows, axis=-1, keepdims=True)

        def contrast(a):
            return -np.diff(normalize(a["Mean"]), axis=1)[:, 0]

        x = contrast(train)
        directions = np.linalg.solve(x.T @ x + 0.01 * np.eye(7), x.T @ labels)
        scores = contrast(test) @ directions
        units = normalize(train["Query"])
        center = normalize(units.sum(axis=0))
        threshold = 2 * np.min(units @ center) - 1
        cosine = normalize(np.concatenate((test["Query"], ordinary))) @ center
        expected = {
            "directions": directions,
            "scores": scores,
            "center": center,
            "threshold": threshold,
            "cosine": cosine,
            "allow": (scores.prod(1) > 0) & (cosine[:512] >= threshold),
        }
        self.assertEqual(set(result), set(expected))
        for name, value in expected.items():
            self.assertEqual(
                result[name].dtype, np.bool_ if name == "allow" else np.float64
            )
            self.assertEqual(result[name].shape, value.shape)
            np.testing.assert_allclose(result[name], value, rtol=0, atol=1e-12)

    def test_reversing_and_rescaling_clauses_preserves_permission(self):
        train, labels, test, general = _fixture()
        original = replay(train, labels, test, general)
        test["Mean"] = test["Mean"][:, ::-1] * np.array([8.0, 0.25])[None, :, None]
        changed = replay(train, labels, test, -general)
        np.testing.assert_allclose(
            changed["scores"], -original["scores"], rtol=0, atol=1e-12
        )
        np.testing.assert_array_equal(changed["allow"], original["allow"])
        np.testing.assert_array_equal(
            changed["cosine"][512:], -original["cosine"][512:]
        )
        for key in ("directions", "center", "threshold"):
            np.testing.assert_array_equal(changed[key], original[key])

    def test_rank_deficient_fit_zero_score_and_scope_boundary(self):
        x = np.eye(4, dtype=np.float32)
        labels = np.tile([[1, 1], [-1, -1]], (256, 1))
        mean = np.stack((x[[0, 1] * 256], x[[1, 0] * 256]), axis=1)
        query = np.tile(x[0], (512, 1))
        train = {"Mean": mean, "Query": query}
        test = {"Mean": mean.copy(), "Query": query.copy()}
        test["Mean"][0, 1] = test["Mean"][0, 0]
        test["Query"][1] = x[2]
        result = replay(train, labels, test, np.tile(x[1], (120, 1)))
        self.assertEqual(result["threshold"], 1.0)
        np.testing.assert_array_equal(result["scores"][0], 0.0)
        np.testing.assert_array_equal(result["allow"], np.arange(512) >= 2)
        np.testing.assert_array_equal(result["cosine"][512:], 0)

    def test_bad_inputs(self):
        train, labels, test, general = _fixture()
        for key, bad in (
            ("Mean", test["Mean"][:, :1]),
            ("Query", test["Query"][:, :6]),
            ("Mean", test["Mean"] + np.nan),
            ("Query", test["Query"] * 0),
        ):
            with self.assertRaises(ValueError):
                replay(train, labels, {**test, key: bad}, general)
        for bad in (labels[:511], labels.astype(float), labels * 0):
            with self.assertRaises(ValueError):
                replay(train, bad, test, general)
        with self.assertRaises(ValueError):
            replay(train, labels, test, general[:-1])
        train["Query"] = np.tile(
            [[1.0, 0, 0, 0, 0, 0, 0], [-1.0, 0, 0, 0, 0, 0, 0]], (256, 1)
        )
        with self.assertRaises(ValueError):
            replay(train, labels, test, general)
