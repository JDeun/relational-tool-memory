import json
import unittest

import numpy as np
from night_gate import _initial, _loss_and_grad, fit, predict

SEED = 488801001


def _sample(size):
    rng = np.random.default_rng(SEED)
    x = np.empty((size, 7, 3))
    x[:, :, 0] = rng.uniform(0.01, 0.99, (size, 7))
    x[:, :, 1] = rng.integers(0, 500, (size, 7))
    x[:, :, 2] = rng.integers(0, 366, (size, 7))
    return x, rng.integers(2, size=size)


def _checkpoint(w, mode):
    return {
        "mode": "inside" if mode in ("off", "reverse") else mode,
        "weights": {key: v.tolist() for key, v in w.items()},
    }


class NightGateTest(unittest.TestCase):
    def test_gradient_against_probability_loss(self):
        x, y = _sample(5)
        w = _initial(np.random.default_rng(SEED))

        def bce(mode):
            q = predict(x, _checkpoint(w, mode), mode)
            return -np.mean(y * np.log(q) + (1 - y) * np.log1p(-q))

        eps = 1e-5
        for mode in ("inside", "refit", "late"):
            loss, gradient = _loss_and_grad(x, y, w, mode)
            self.assertAlmostEqual(loss, bce(mode), places=13)
            for key, value in w.items():
                numerical = np.empty_like(value)
                for i in np.ndindex(value.shape):
                    saved = value[i]
                    value[i] = saved + eps
                    plus = bce(mode)
                    value[i] = saved - eps
                    minus = bce(mode)
                    value[i] = saved
                    numerical[i] = (plus - minus) / (2 * eps)
                np.testing.assert_allclose(
                    gradient[key],
                    numerical,
                    atol=2e-9,
                    rtol=1e-6,
                    err_msg=f"{mode}/{key}",
                )

    def test_context_controls(self):
        x, _ = _sample(7)
        w = _initial(np.random.default_rng(SEED))
        for v in w.values():
            v.fill(0)
        w["bias"][0] = 0.4
        w["read"][:, 0] = [0.5, -1.2, 0.35, 1.6]
        w["out"][0] = 1.0
        for mode in ("inside", "reverse", "off", "late", "refit"):
            expected = []
            for row in x:
                p, _, age = row.T
                z = np.log(p / (1 - p)) / 5
                z_age = np.log1p(age) / 6
                read = (
                    0.5 * (z - z[0])
                    - 1.2 * (z - z[1])
                    + 0.35 * (z.max() - z.min())
                    + 1.6 * (z_age - z_age[1])
                )
                if mode in ("off", "refit"):
                    read.fill(0)
                if mode == "reverse":
                    read = read[::-1]
                score = np.tanh(0.4) + read if mode == "late" else np.tanh(0.4 + read)
                expected.append(np.average(p, weights=np.exp(score)))
            np.testing.assert_allclose(
                predict(x, _checkpoint(w, mode), mode), expected, atol=1e-14, rtol=0
            )

    def test_deterministic_checkpoint_and_partial_batch(self):
        x, y = _sample(263)
        for mode in ("inside", "late", "refit"):
            state = json.loads(json.dumps(fit(x, y, SEED, mode), allow_nan=False))
            self.assertEqual(state, fit(x, y, SEED, mode))
            self.assertEqual(len(state["loss"]), 3)
            initial = _initial(np.random.default_rng(SEED))
            same_read = np.array_equal(initial["read"], state["weights"]["read"])
            self.assertEqual(same_read, mode == "refit")
            self.assertFalse(
                np.array_equal(initial["identity"], state["weights"]["identity"])
            )
            q = predict(x, state, mode)
            self.assertEqual(q.shape, (263,))
            self.assertEqual(q.dtype, np.float64)
            self.assertTrue(np.all(q >= x[:, :, 0].min(axis=1)))
            self.assertTrue(np.all(q <= x[:, :, 0].max(axis=1)))
            np.testing.assert_allclose(q[-7:], predict(x[-7:], state, mode), atol=1e-14)

    def test_near_endpoint_and_unanimous_experts(self):
        x, _ = _sample(2)
        x[:, :, 0] = np.array([1e-280, np.nextafter(1.0, 0.0)])[:, None]
        y = np.array([1, 0])
        state = fit(x, y, SEED, "inside")
        self.assertTrue(np.isfinite(state["loss"]).all())
        np.testing.assert_array_equal(predict(x, state, "inside"), x[:, 0, 0])

    def test_reject_wrong_controls_and_inputs(self):
        x, y = _sample(1)
        state = fit(x, y, SEED, "late")
        with self.assertRaises(ValueError):
            predict(x, state, "off")
        with self.assertRaises(ValueError):
            fit(x, y, SEED, "reverse")
        with self.assertRaises(ValueError):
            fit(x, [2], SEED, "inside")
        with self.assertRaises(ValueError):
            predict(x[:, :6], state, "late")
        for column, invalid in ((0, 0), (0, 1), (1, -1), (2, -1), (2, np.nan)):
            bad = x.copy()
            bad[0, 0, column] = invalid
            with self.assertRaises(ValueError):
                predict(bad, state, "late")
