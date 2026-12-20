"""Recompute every learned R5772 prediction using only NumPy and stored weights."""

import unittest

import numpy as np
import rtm_rounding_histories as data


def logistic(x):
    return 1 / (1 + np.exp(-x))


def neural(x, weights, enabled):
    wx, wh, bx, bh, w, b = np.split(weights.astype(float), [216, 408, 432, 456, 464])
    h = np.zeros((len(x), 8))
    relation = np.zeros_like(h)
    scale = 0
    for frame in x.astype(float).transpose(1, 0, 2):
        xr, xz, xn = np.split(frame @ wx.reshape(24, 9).T + bx, 3, axis=1)
        hr, hz, hn = np.split(h @ wh.reshape(24, 8).T + bh, 3, axis=1)
        candidate = np.tanh(xn + logistic(hr + xr) * hn)
        h = candidate + logistic(hz + xz) * (h - candidate)
        relation = 0.875 * relation + (2 * frame[:, 8:9] - 1) * h
        scale = 0.875 * scale + 1
    relation /= scale
    score = h @ w + b
    if enabled:
        score += relation[:, 4:] @ w[4:]
    return logistic(score), np.column_stack([h, relation])


class Reliability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = data.base.DEST.with_name(
            "rtm-autoresearch-5772-rounding-reliability.npz"
        )
        if not path.is_file():
            raise unittest.SkipTest("No R5772 weights")
        with np.load(path, allow_pickle=False) as saved:
            cls.v = {k: saved[k] for k in saved.files}

    def test_separate_history(self):
        v = self.v
        x, y = data.training()
        np.testing.assert_array_equal(v["trainX"], x)
        np.testing.assert_array_equal(v["trainY"], y)
        np.testing.assert_array_equal(v["x"], data.blind())
        self.assertFalse(set(map(bytes, x)).intersection(map(bytes, v["x"])))
        self.assertEqual(len(set(map(bytes, v["x"]))), 2048)
        np.testing.assert_array_equal(v["permutation"], data.permutation(2048))
        np.testing.assert_array_equal(v["x"], v["restoredX"])

    def test_saved_states_and_gru_equations(self):
        v = self.v
        self.assertEqual(v["weights"].shape, (3, 2, 465))
        for xkey, pkey, skey in (
            ("x", "probabilities", "states"),
            ("badX", "badProbabilities", "badStates"),
        ):
            x = v[xkey]
            shuffled = x[np.arange(len(x))[:, None], v["permutation"]]
            for i, (model, plain) in enumerate(v["weights"]):
                for a, (w, hist, enabled) in enumerate(
                    (
                        (model, x, True),
                        (plain, x, False),
                        (model, x, False),
                        (model, shuffled, True),
                    )
                ):
                    probability, state = neural(hist, w, enabled)
                    np.testing.assert_allclose(
                        v[pkey][i, 8 + a], probability, rtol=0, atol=1e-6
                    )
                    np.testing.assert_allclose(v[skey][i, a], state, rtol=0, atol=2e-6)
        np.testing.assert_array_equal(v["states"], v["restoredStates"])
        np.testing.assert_array_equal(v["states"][:, 0], v["states"][:, 2])
        self.assertTrue(np.any(v["badStates"] != v["states"]))
