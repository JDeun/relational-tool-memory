"""Synthetic checks for independent R7592 history enumeration."""

import unittest
from math import comb

import numpy as np
import rtm_repair_memorenew_verify as audit
from test_repair_memoaudit_verify import fixture


class MemoRenewVerify(unittest.TestCase):
    def test_belief_symmetry_and_unconditional_usage(self):
        # Compute individual count probabilities via the binomial law.
        def pmf(n, p):
            return comb(2, n) * p**n * (1 - p) ** (2 - n)

        belief, matched, marks = audit._plan(audit._joint())
        fixture_rates = fixture()["rates"]
        nonzero = used = 0.0
        for key in np.ndindex(3, 3, 3, 3):
            a, b, c, d = key
            mass = nearer = single = 0.0
            for first, last in fixture_rates:
                old = pmf(a, first) * pmf(b, last)
                for chance, p, q in ((0.75, first, last), (0.25, last, first)):
                    weight = chance * old * pmf(c, p) * pmf(d, q) / 5
                    mass += weight
                    nearer += weight * (q - p)
                    single += weight * (p + q - 2 * p * q)
            self.assertAlmostEqual(belief[key], nearer / single)
            self.assertEqual(belief[key], -belief[b, a, d, c])
            signal = d - c if d != c else b - a
            self.assertEqual(marks[key][2], 1 if signal > 0 else 2 if signal < 0 else 0)
            if signal:
                nonzero += mass
            if abs(nearer) >= single / 4:
                used += mass
        self.assertEqual(matched.shape, ())
        self.assertAlmostEqual(float(matched), used / nonzero)

    def test_exact_quarter_and_unconditional_gate(self):
        # With one source correct, a 5:3 ratio corresponds exactly to 1/4.
        joint = np.zeros((3, 3, 3, 3, 2, 2, 2), np.int64)
        joint[..., 0, 1] = 1
        joint[..., 1, 0] = 1
        joint[0, 1, 0, 1, :, 0, 1] = 5
        joint[0, 1, 0, 1, :, 1, 0] = 3
        joint[1, 0, 0, 0, :, 1, 0] = 4
        joint[1, 0, 0, 0, :, 0, 1] = 3
        joint[1, 0, 0, 0, :, 0, 0] = 9
        belief, matched, marks = audit._plan(joint)
        self.assertEqual(belief[0, 1, 0, 1], 0.25)
        self.assertEqual(marks[0, 1, 0, 1, 0], 1)
        self.assertEqual(marks[1, 0, 0, 0, 0], 0)
        self.assertAlmostEqual(float(matched), 8 / (8 + 7 + 9))

    def test_stable_reversed_conflict_and_controls(self):
        x = fixture()
        for a, b in np.ndindex(2, 2):
            v = x["paths"][:, :, :, a, b]
            v[..., 1] = 1 - 2 * a
            v[..., 2] = 2 * b - 1
            v[..., 3] = 0
            v[..., 7] = -v[..., 0]
        z, y = audit.rebuild(x)
        e, c = y["expected"], y["conflict"]
        np.testing.assert_allclose(e[..., 0:7], 0.645 + 0.33 * c[..., 0:7])
        np.testing.assert_allclose(e[..., 6], 0.81)
        np.testing.assert_allclose(e[..., 7], 0.81)
        np.testing.assert_allclose(e[..., 8], 0.19)
        np.testing.assert_allclose(e[..., 9], 0.50)
        np.testing.assert_allclose(e[..., 10], 1 - e[..., 0])
        np.testing.assert_allclose(e[:, 0, 3] + e[:, 1, 3], 1.62)
        np.testing.assert_allclose(e[:, 0, 4], e[:, 1, 4])
        np.testing.assert_allclose(e[:, 1, 5], 0.81)
        for scores in (e, c):
            np.testing.assert_allclose(
                scores[..., 1] - scores[..., 6],
                z["matched"] * (scores[..., 2] - scores[..., 6]),
            )
        np.testing.assert_allclose(y["mix"], 0.75 * e[:, 0] + 0.25 * e[:, 1])
        audit.verify(x, z, y)
        with self.assertRaises(AssertionError):
            audit.verify(x, dict(z, matched=np.array(0.99)), y)
        with self.assertRaises(AssertionError):
            audit.verify(x, z, dict(y, conflict=e))

    def test_one_task_and_repeated_folds(self):
        x = fixture()
        v = x["paths"]
        v.fill(0)
        v[1, 18, 4, 0] = 1
        v[1, 18, 4, 1] = -1
        _, y = audit.rebuild(x)
        np.testing.assert_allclose(y["expected"][0], 0.5)
        np.testing.assert_allclose(y["expected"][1], 0.5 + 0.31 / 256)
        np.testing.assert_allclose(y["conflict"], 0.5)
        x["groups"][0, 2] = 1
        with self.assertRaises(ValueError):
            audit.rebuild(x)


if __name__ == "__main__":
    unittest.main()
