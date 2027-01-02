"""Synthetic fixtures for R7544. No stored predictions are required."""

import unittest

import numpy as np
import rtm_repair_memoskip_policy as policy
import rtm_repair_memoskip_score as score
import rtm_repair_memoskip_verify as verify


def fixture():
    # The primary predicts the past. Its single readings identify their
    # observed records, and favor rechecking the past on disagreement.
    x = np.zeros((2, 32, 2, 2, 2, 2, 2, 7, 9))
    for w in range(2):
        sign = 1 - 2 * w
        x[..., w, :, 0] = sign * np.array([1, -1, 1, 1, 1, -1, 2])
    # Five controls always agree on individual readings and tie jointly.
    # Cosine always reruns the recent check because the old reading ties.
    x[..., 2, 1:7] = 1
    x[..., 6, 1:6] = 1
    return {"margin": x, "paths": np.sign(x).astype(np.int8)}


class MemoSkipVerify(unittest.TestCase):
    def test_asymmetric_synthetic_controls(self):
        rng = np.random.default_rng(7544)
        margin = rng.integers(-3, 4, size=(2, 32, 2, 2, 2, 2, 2, 7, 9)).astype(float)
        margin[..., 5, :] = margin[..., ::-1, 0, :]
        margin[..., 1, :] = margin[..., ::-1, 4, :]
        margin[..., 3, :] = margin[..., 0, :]
        x = {
            "margin": margin,
            "paths": np.sign(margin).astype(np.int8),
            "states": np.array(policy.STATES),
            "methods": np.array(policy.METHODS),
        }
        z = policy.actions(x)
        verify.verify(x, z, score.evaluate(z))

    def test_decisions_and_boundary(self):
        x = fixture()
        z = verify.decisions(x)
        np.testing.assert_array_equal(z["repeat"][0, 0, 0, 0], [[0, 1], [1, 0]])
        np.testing.assert_array_equal(z["single"][1, 0, 0, 0], [[1, -1], [1, -1]])
        np.testing.assert_array_equal(z["joint"][1, 0, 0, 0], [[1, 1], [-1, -1]])
        np.testing.assert_array_equal(
            z["past"][0, :, 0, 0, 0, 0], [1, 0.5, 0.5, 0.5, 0.5, 0.5, 0]
        )
        np.testing.assert_array_equal(z["repeat"][0, 6], True)
        x["margin"][0, 0, 0, 0, 0, 0, 0, 6, 0] = 1 + 5e-13
        x["margin"][0, 0, 0, 0, 0, 1, 1, 6, 0] = -1 - 2e-12
        altered = verify.decisions(x)
        self.assertEqual(altered["past"][0, 0, 0, 0, 0, 1], 0.5)
        self.assertEqual(altered["past"][0, 0, 0, 1, 1, 0], 1)

    def test_exact_expectations_and_common_gate(self):
        x = fixture()
        z = verify.decisions(x)
        y = verify.rebuild(z)
        for j, (p, q) in enumerate(
            ((0.05, 0.35), (0.1, 0.25), (0.2, 0.2), (0.25, 0.1), (0.35, 0.05))
        ):
            call = p * (1 - q) + (1 - p) * q
            good = (1 - p) * (1 - q)
            noisy = good + 0.9 * call
            always = np.array([1, 0.9, (0.9 + 1 - p) / 2])
            actual = y["expected"][0, 0, :, j]
            np.testing.assert_allclose(y["counts"][:, 0, j], call)
            np.testing.assert_allclose(
                actual[:, 0], [1 - p * q, noisy, (noisy + 1 - p) / 2]
            )
            np.testing.assert_allclose(actual[:, 1], always)
            np.testing.assert_allclose(
                actual[:, 2], call * always + (1 - call) * (1 - p)
            )
            np.testing.assert_allclose(actual[:, 3], 1 - p)
            np.testing.assert_allclose(actual[:, 4], 1 - q)
            np.testing.assert_allclose(actual[:, 5], 1 - p)
        np.testing.assert_array_equal(y["adjusted"], 24 / 65536)
        np.testing.assert_array_equal(y["passed"], True)
        np.testing.assert_array_equal(
            y["valid"], [[False, True, True, True, True, True, False]] * 2
        )
        verify.verify(x, z, y)
        with self.assertRaises(AssertionError):
            verify.verify(x, z, dict(y, passed=~y["passed"]))
        with self.assertRaises(AssertionError):
            verify.verify(x, dict(z, past=1 - z["past"]), y)

    def test_language_matching_and_grouping(self):
        z = verify.decisions(fixture())
        # In one language, always call and always choose the useful record.
        # In the other, never call. A global average would mix in calls on
        # the second language, where the selected record is uninformative.
        z["repeat"][:, 0, :, :4] = True
        z["repeat"][:, 0, :, 4:] = False
        z["past"][:, 0, :, 4:] = 0
        y = verify.rebuild(z)
        np.testing.assert_array_equal(y["counts"][0, 0], [[1, 0]] * 5)
        np.testing.assert_allclose(
            y["expected"][0, 0, :, :, 0], y["expected"][0, 0, :, :, 2]
        )
        common = np.zeros((2, 7, 32, 8), dtype=np.int64)
        common[0, 0, :, :4] = 5 * 64000
        common[1, 0, :16] = 5 * 64000
        common[1, 1:, 16:] = 5 * 64000
        adjusted, passed = verify._paired(common)
        self.assertFalse(passed.any())
        np.testing.assert_array_equal(adjusted[1], 1)

    def test_reject_hidden_truth_and_invalid_margins(self):
        x = fixture()
        x["margin"][1, 0, 1, 1, 1, 1, 0, 5, 0] = 1
        x["paths"] = np.sign(x["margin"]).astype(np.int8)
        with self.assertRaises(ValueError):
            verify.decisions(x)
        x = fixture()
        x["margin"][0, 0, 0, 0, 0, 0, 0, 6, 0] = np.nan
        with self.assertRaises(ValueError):
            verify.decisions(x)
