"""Closed-form sensitivity curves for synthetic action policies."""

import unittest

import numpy as np
from rtm_repair_memoquotashift_verify import verify
from test_repair_memoquotaact_verify import fixture


def synthetic():
    d, y, _ = fixture()
    del d["weight"]
    a = y["pred"]
    direct = y["direct"][:, 0]
    a[0, :, 0] = direct
    a[1, :, 0] = y["direct"][:, 2]
    a[:, :, 5] = y["direct"][:, 2]
    # Four unambiguous cases absent from model 1's no-history successes.
    a[1, :16:4, 5, 1] = 1
    a[:, :, 7] = direct[np.arange(64) ^ 4]
    a[:, :, 8] = a[:, :, 0]
    a[:, :, 9, 1] = 1
    coeff = np.array(
        [
            [[0.5, 0.5], [0.75, 0], [1, -0.5], [0.5, 0.5], [0, 0], [0.5, 0.5]],
            [[0.75, 0], [0.6875, 0], [1, -0.5], [0.75, 0], [0, 0], [0.5, 0.5]],
        ]
    )
    r = np.arange(9)[:, None, None] / 8
    accuracy = coeff[..., 0] + r * coeff[..., 1]
    return (
        d,
        y,
        {
            "accuracy": accuracy,
            "coeff": coeff,
            "delta": accuracy[:, :, 0] - accuracy[:, :, 1],
            "pass": np.array([False, True]),
        },
    )


class TestReliabilityAudit(unittest.TestCase):
    def test_closed_form_without_saved_weights(self):
        d, y, z = synthetic()
        result = verify(d, y, z)
        for key in z:
            np.testing.assert_array_equal(result[key], z[key])

    def test_wrong_gain_and_safety_criteria(self):
        d, y, z = synthetic()
        # A three-case gain of 12/256 misses the required five points.
        y["pred"][1, 0, 5] = y["pred"][1, 0, 0]
        z["accuracy"][:, 1, 1] += 1 / 64
        z["coeff"][1, 1, 0] += 1 / 64
        z["delta"][:, 1] -= 1 / 64
        with self.assertRaises(AssertionError):
            verify(d, y, z)
        z["pass"][1] = False
        verify(d, y, z)

    def test_reject_modified_scores_or_layout(self):
        for key in ("accuracy", "coeff", "delta", "pass"):
            d, y, z = synthetic()
            z[key].flat[0] = 1
            with self.subTest(key=key), self.assertRaises(AssertionError):
                verify(d, y, z)
        d, y, z = synthetic()
        with self.assertRaises(ValueError):
            verify(d, y, {**z, "pass": z["pass"].astype(int)})
        with self.assertRaises(ValueError):
            verify(d, {**y, "pred": y["pred"][:, :63]}, z)


if __name__ == "__main__":
    unittest.main()
