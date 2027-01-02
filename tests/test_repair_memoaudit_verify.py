"""Synthetic checks of the sign-only audit and paired inference."""

import unittest
from math import comb

import numpy as np
import rtm_repair_memoaudit_verify as verify


def fixture():
    paths = np.zeros((2, 32, 8, 2, 2, 3, 8), dtype=np.int8)
    for a, b in np.ndindex(2, 2):
        first, last = 1 - 2 * a, 1 - 2 * b
        row = paths[:, :, :, a, b]
        # Controls resolve agreement, otherwise they split. The audited
        # reader follows the sign and splits on a tied audit.
        row[:] = (first + last) // 2
        row[..., 1, 0] = first
        row[..., 2, 0] = last
    return {
        "paths": paths,
        "groups": np.arange(32).reshape(4, 8).T,
        "rates": np.array(
            [[0.05, 0.35], [0.10, 0.25], [0.20, 0.20], [0.25, 0.10], [0.35, 0.05]]
        ),
    }


def prefer_first(p, q):
    # Independent check via two four-trial binomial counts.
    def pmf(x, n):
        return comb(4, n) * x**n * (1 - x) ** (4 - n)

    return sum(
        pmf(p, i) * pmf(q, j) * (1 if i < j else 0.5)
        for i in range(5)
        for j in range(i, 5)
    )


class MemoAuditVerify(unittest.TestCase):
    def test_stable_reversed_and_single_error(self):
        z = fixture()
        y = verify.rebuild(z)
        stable = 0
        for p, q in z["rates"]:
            prob = prefer_first(p, q)
            stable += (prob * (1 - p) + (1 - prob) * (1 - q)) / 5
        reverse = 1.62 - stable
        np.testing.assert_allclose(y["expected"][:, :, 0], [[stable, reverse]] * 2)
        np.testing.assert_allclose(y["expected"][:, :, 1:], 0.81)
        np.testing.assert_allclose(y["conflict"][:, :, 1:], 0.5)
        # Both correct with probability .645. Exactly one wrong with .33.
        np.testing.assert_allclose(
            y["conflict"][:, :, 0], (y["expected"][:, :, 0] - 0.645) / 0.33
        )
        np.testing.assert_allclose(y["gain"], [[stable - 0.81, reverse - 0.81]] * 2)
        np.testing.assert_array_equal(y["adjusted"], 28 / 65536)
        np.testing.assert_array_equal(y["passed"], True)
        verify.verify(z, y)
        with self.assertRaises(AssertionError):
            verify.verify(z, dict(y, conflict=y["expected"]))

    def test_one_omission_and_seven_appearances(self):
        z = fixture()
        # A single task with one independent display group. Its otherwise
        # tied choices now always take the first source.
        z["paths"].fill(0)
        z["paths"][1, 17, 4, 0, :, :, :] = 1
        z["paths"][1, 17, 4, 1, :, :, :] = -1
        y = verify.rebuild(z)
        np.testing.assert_allclose(y["expected"][0], 0.5)
        np.testing.assert_allclose(y["expected"][1], 0.5 + 0.31 / 256)
        np.testing.assert_allclose(y["conflict"], 0.5)
        np.testing.assert_array_equal(y["adjusted"], 1)
        z["groups"][3, 2] = z["groups"][4, 2]
        with self.assertRaises(ValueError):
            verify.rebuild(z)

    def test_exact_thresholds_and_large_masses(self):
        totals = np.zeros((2, 32, 8, 8), np.int64)
        totals[0, ..., 0] = verify._UNIT // 100
        totals[1, ..., 0] = verify._UNIT // 50
        adjusted, passed = verify._paired(totals)
        np.testing.assert_array_equal(adjusted, 28 / 65536)
        np.testing.assert_array_equal(passed[0], [0, 0, 0, 1, 0, 0, 0])
        np.testing.assert_array_equal(passed[1], True)
        totals[0, ..., 0] = verify._UNIT
        totals[1, ..., 1:] = verify._UNIT
        adjusted, passed = verify._paired(totals)
        np.testing.assert_array_equal(passed[0], True)
        np.testing.assert_array_equal(passed[1], False)

    def test_paired_style_language_and_invalid_inputs(self):
        totals = np.zeros((2, 32, 8, 8), np.int64)
        totals[0, :, :4, 0] = verify._UNIT
        totals[1, :16, :, 0] = verify._UNIT
        totals[1, 16:, :, 1:] = verify._UNIT
        adjusted, passed = verify._paired(totals)
        np.testing.assert_array_equal(adjusted[1], 1)
        self.assertFalse(passed.any())
        for name in ("paths", "rates"):
            z = fixture()
            z[name].flat[0] = 2
            with self.assertRaises(ValueError):
                verify.rebuild(z)

    def test_audit_count_mass(self):
        np.testing.assert_array_equal(verify._audit(0, 0), [20**8, 0, 0])
        np.testing.assert_array_equal(verify._audit(0, 20), [0, 20**8, 0])
        np.testing.assert_array_equal(verify._audit(20, 0), [0, 0, 20**8])
        np.testing.assert_array_equal(
            verify._audit(10, 10), np.array([70, 93, 93]) * 10**8
        )
