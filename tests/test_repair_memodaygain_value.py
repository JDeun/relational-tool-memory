"""Synthetic checks of net-value and error estimates, including harmful rereads."""

import unittest

import numpy as np
from rtm_repair_memodaygain_value import fit, predict


def fixture():
    rng = np.random.default_rng(85899)
    h = (rng.normal(size=(128, 7)) + 5).astype(np.float32)
    final = 2 * rng.normal(size=h.shape) - 1
    first = rng.normal(size=(3, 11, 128)).astype(np.float32)
    dual = rng.normal(size=first.shape)
    signs = rng.choice(np.array([-1, 1], dtype=np.int64), 128)
    # One gain, one loss, one case still wrong, one still right.
    signs[:4] = (1, -1, -1, 1)
    first[..., :4] = (-1, -1, 0, 0)
    dual[..., :4] = 0
    return h, final, first, dual, signs


def design(h, final, margins, center):
    vectors = []
    for row, last, margin in zip(h, final, margins, strict=True):
        a, b = row - center[0], last - center[1]
        x = np.r_[a / np.linalg.norm(a), b / np.linalg.norm(b)] / np.sqrt(2)
        choice = 1 if margin >= 0 else -1
        t = np.tanh(float(margin))
        vectors.append(np.r_[x, x * choice, choice, abs(t), t, 1.0])
    return np.stack(vectors)


class GainEstimatorTest(unittest.TestCase):
    def test_primal_with_unpenalized_intercept_and_sign_ties(self):
        h, final, first, dual, signs = fixture()
        model = fit(h, final, first, dual, signs)
        for key, shape in {
            "center": (2, 7),
            "weight": (3, 11, 31, 2),
            "bias": (3, 11, 2),
            "target": (3, 11, 128, 2),
        }.items():
            self.assertEqual(model[key].shape, shape)
            self.assertEqual(model[key].dtype, np.float64)
            self.assertTrue(np.isfinite(model[key]).all())
        center = np.stack([z.astype(float).mean(0) for z in (h, final)])
        np.testing.assert_array_equal(model["center"], center)
        np.testing.assert_array_equal(
            model["target"][0, 0, :4], [[1, 1], [-1, 0], [0, 1], [0, 0]]
        )
        for i in ((0, 0), (1, 10), (2, 9)):
            x = design(h, final, first[i], center)
            miss = (np.where(first[i] < 0, -1, 1) != signs).astype(float)
            after = (np.where(dual[i] < 0, -1, 1) != signs).astype(float)
            y = np.column_stack([miss - after, miss])
            np.testing.assert_array_equal(model["target"][i], y)
            penalty = np.eye(x.shape[1])
            penalty[-1, -1] = 0
            expected = np.linalg.solve(x.T @ x + penalty, x.T @ y)
            np.testing.assert_allclose(
                model["weight"][i], expected[:-1], atol=1e-12, rtol=1e-12
            )
            np.testing.assert_allclose(
                model["bias"][i], expected[-1], atol=1e-12, rtol=1e-12
            )

    def test_only_first_view_and_frozen_centers_at_inference(self):
        h, final, first, dual, signs = fixture()
        model = fit(h, final, first, dual, signs)
        del model["target"]
        a = h[20:33] + 4
        b = final[20:33] - 1.2
        c = first[..., 20:33] * 0.7
        out = predict(a, b, c, model)
        self.assertEqual(out.dtype, np.float64)
        self.assertEqual(out.shape, (3, 11, 13, 2))
        j = (2, 8)
        x = design(a, b, c[j], model["center"])
        expected = x @ np.vstack([model["weight"][j], model["bias"][j]])
        np.testing.assert_allclose(out[j], expected, atol=1e-12)
        alone = predict(a[5:6], b[5:6], c[..., 5:6], model)
        np.testing.assert_allclose(alone[..., 0, :], out[..., 5, :], atol=1e-12)

    def test_zero_vectors_and_fixed_reread_outcomes(self):
        h, final, first, dual, signs = fixture()
        first.fill(0)
        dual.fill(-1)
        h.fill(5)
        final.fill(1)
        model = fit(h, final, first, dual, signs)
        np.testing.assert_array_equal(model["weight"], np.zeros_like(model["weight"]))
        means = model["target"].mean(axis=2)
        np.testing.assert_array_equal(model["bias"], means)
        score = predict(h[:1], final[:1], first[..., :1], model)
        np.testing.assert_array_equal(score[:, :, 0], means)

    def test_malformed_shapes_types_and_nonfinite_values(self):
        h, final, first, dual, signs = args = fixture()
        for j, bad in (
            (0, h[:127]),
            (0, h[:, :0]),
            (1, final[:, :3]),
            (1, final * np.nan),
            (2, first.astype(int)),
            (2, first[:, :-1]),
            (3, dual * np.nan),
            (4, signs.astype(np.int32)),
            (4, signs * 0),
            (4, signs[:, None]),
        ):
            with self.subTest(j=j), self.assertRaises(ValueError):
                fit(*args[:j], bad, *args[j + 1 :])
        with self.assertRaises(ValueError):
            fit(h[:64], final[:64], first[..., :64], dual[..., :64], signs[:64])
        model = fit(*args)
        for k in ("center", "weight", "bias"):
            for v in (model[k][0], model[k] * np.nan):
                with self.subTest(k=k), self.assertRaises(ValueError):
                    predict(h, final, first, {**model, k: v})
