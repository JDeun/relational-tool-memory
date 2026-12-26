"""Test order reversal, de-shuffling and implementation-wise held-out scoring."""

import unittest

import numpy as np
import rtm_failure_log_score as s


class TestLanguageScore(unittest.TestCase):
    def test_unshuffle_and_label_swap(self):
        permutation = np.random.default_rng(90).permutation(16)
        truth = np.repeat([[-1.0, 1.0]], 8, axis=0)
        logits = np.zeros((16, 2, 2))
        logits[:, 0, 0] = truth.ravel() + 3
        logits[:, 1, 0] = 3 - truth.ravel()
        vals = {
            "logits": logits[permutation],
            "hidden": np.repeat(np.eye(16)[:, None, :], 2, axis=1)[permutation],
        }
        gap, h = s.features(vals, np.argsort(permutation))
        np.testing.assert_allclose(gap.mean(-1), truth, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(h.reshape(16, 16), np.eye(16))
        p = s.candidates(gap, h, np.zeros((8, 2)))
        np.testing.assert_allclose(p[0], s.sigmoid(truth), atol=1e-12, rtol=0)
        np.testing.assert_array_equal(p[2], 1 - p[0])
        self.assertTrue((p[3] > 0.5).all())
        self.assertTrue((p[4] < 0.5).all())

    def test_synthetic_decisions(self):
        p = np.full((2, 8, 8, 2), 0.5)
        p[0, 0, 4:] = [0, 1]
        p[1, 0, :4] = [0, 1]
        result = s.evaluate(p)
        np.testing.assert_array_equal(result["passed"], [True, False])
        np.testing.assert_array_equal(result["paired"][:, 0], [4, 0])
        self.assertGreater(result["independent"][0, 0], result["test"][0, 1])

    def test_realized_stored_costs(self):
        with np.load(s.DEST.with_suffix(".npz")) as v:
            self.assertEqual(v["prob"].shape, (2, 8, 8, 2))
            np.testing.assert_allclose(
                v["risk"][:, :, 4:].mean(-1), v["test"], rtol=0, atol=1e-12
            )
            np.testing.assert_allclose(
                v["prob"][:, 0], s.sigmoid(v["scores"].mean(-1)), rtol=0, atol=1e-12
            )
            np.testing.assert_allclose(
                v["test"][:, 1], 0.0759488344812657, rtol=0, atol=1e-12
            )
            np.testing.assert_allclose(
                v["test"][:, -1], 0.06587543261536724, rtol=0, atol=1e-12
            )
            np.testing.assert_array_equal(v["prob"][0, 5], v["prob"][1, 5])
            np.testing.assert_array_equal(
                v["passed"], (v["paired"][:, 0] >= 3) & (v["gain"][:, 0] >= 0.001)
            )
