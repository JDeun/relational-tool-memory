"""Synthetic independent primal and contamination checks for the nested fits."""

import unittest

import numpy as np
from rtm_repair_memodaydory_field_fit import heads
from rtm_repair_memodaydory_site_fit import fit


def _example(dtype=np.float64):
    z = np.arange(8 * 8 * 5).reshape(8, 8, 5)
    earlier = np.sin(z**2 * 0.01).astype(dtype)
    current = np.cos(z * 0.21 + 1).astype(dtype)
    earlier[2, 7] = 0
    current[1, 2] = 0
    truth = ((np.arange(64) ** 2 * 19) % 23 < 11).reshape(8, 8)
    return earlier, current, truth


def _normalize(x):
    x = x.astype(float)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-15)


def _primal(x, y, groups):
    state = x[groups].reshape(-1, x.shape[-1])
    target = 2 * y[groups].ravel() - 1
    return np.linalg.solve(state.T @ state + np.eye(x.shape[-1]), state.T @ target)


class FieldFitTest(unittest.TestCase):
    def test_explicit_independent_inner_fits_and_rms(self):
        for dtype in (np.float32, np.float64):
            earlier, current, y = _example(dtype)
            result = heads(earlier, current, y)
            self.assertEqual(
                set(result), {"level", "trend", "relation", "weight", "scales"}
            )
            for key, cols in (
                ("level", 8),
                ("trend", 8),
                ("relation", 4),
                ("weight", 5),
                ("scales", 3),
            ):
                self.assertEqual(result[key].dtype, np.float64)
                self.assertEqual(result[key].shape, (8, cols))
            x = _normalize(current)
            delta = _normalize(x - _normalize(earlier))
            p, q = x[:, ::2], x[:, 1::2]
            relation = np.concatenate([abs(p - q), p * q], axis=-1)
            same = y[:, ::2] == y[:, 1::2]
            for outer in range(8):
                seven = [i for i in range(8) if i != outer]
                w, _ = fit(current[seven], y[seven])
                np.testing.assert_array_equal(result["weight"][outer], w)
                for col, (name, data, target) in enumerate(
                    (("level", x, y), ("trend", delta, y), ("relation", relation, same))
                ):
                    pred = data[outer] @ _primal(data, target, seven)
                    np.testing.assert_allclose(
                        result[name][outer], pred, rtol=1e-12, atol=1e-12
                    )
                    scores = []
                    for inner in seven:
                        six = [i for i in seven if i != inner]
                        scores.extend(data[inner] @ _primal(data, target, six))
                    self.assertEqual(len(scores), 28 if col == 2 else 56)
                    expected = np.sqrt(np.mean(np.square(scores)))
                    self.assertAlmostEqual(
                        result["scales"][outer, col], expected, places=12
                    )

    def test_whole_scenario_hidden_from_both_fit_and_scales(self):
        earlier, current, truth = _example()
        ref = heads(earlier, current, truth)
        for i in (0, 3, 7):
            changed = truth.copy()
            changed[i, ::2] ^= True
            after = heads(earlier, current, changed)
            for key in ref:
                np.testing.assert_array_equal(after[key][i], ref[key][i])
            x, h = earlier.copy(), current.copy()
            x[i] = -x[i, ::-1]
            h[i] = h[i, ::-1]
            perturbed = heads(x, h, truth)
            for key in ("weight", "scales"):
                np.testing.assert_array_equal(perturbed[key][i], ref[key][i])
            self.assertFalse(np.array_equal(ref["level"][i], perturbed["level"][i]))

    def test_invariance_under_endpoint_rescaling_and_stationary_trends(self):
        earlier, current, y = _example()
        scale = 2.0 ** (np.arange(64).reshape(8, 8, 1) % 11 - 4)
        ref = heads(earlier, current, y)
        moved = heads(earlier * scale, current / scale, y)
        for key in ref:
            np.testing.assert_array_equal(ref[key], moved[key])
        stationary = heads(current * scale, current, y)
        np.testing.assert_array_equal(stationary["trend"], 0)
        np.testing.assert_array_equal(stationary["scales"][:, 1], 0)
        for key in ("level", "relation", "weight"):
            np.testing.assert_array_equal(stationary[key], ref[key])
        for value in heads(0 * earlier, 0 * current, y).values():
            np.testing.assert_array_equal(value, 0)

    def test_invalid_panels(self):
        x, h, y = _example()
        for args in (
            (x[:7], h[:7], y[:7]),
            (x[:, :, 1:], h, y),
            (x, h, y[:, ::2]),
            (x, h, y.astype(int)),
            (x.astype(np.float16), h, y),
            (x, h.astype(np.float16), y),
            (x * np.nan, h, y),
            (x, h * np.nan, y),
        ):
            with self.assertRaises(ValueError):
                heads(*args)
