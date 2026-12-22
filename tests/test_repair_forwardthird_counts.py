"""R7383. Independent analytic checks on rational world and copy probabilities."""

import unittest
from fractions import Fraction

import numpy as np
from rtm_repair_forwardthird_counts import _ENV, _joint, _prefer_probe, laws


class ForwardThirdCounts(unittest.TestCase):
    def test_exact_observation_table(self):
        # Conditional on agreeing history, the first bit agrees with
        # probability .635. A mismatch has equal mass in either order.
        agree = Fraction(127, 200)
        off = Fraction(19, 400)
        same = np.array([[agree - off, off], [off, 1 - agree - off]]) * Fraction(3, 8)
        split = np.array([[Fraction(1, 2) - off, off], [off, Fraction(1, 2) - off]]) / 8
        expected = np.stack((same, same[::-1, ::-1], split, split))
        for parameters in _ENV:
            for shared in (False, True):
                actual, _ = _joint(*parameters, shared)
                np.testing.assert_array_equal(actual, expected)
                self.assertTrue(all(isinstance(x, Fraction) for x in actual.flat))
        result = laws()
        np.testing.assert_array_equal(
            result["two"], np.stack([expected, expected]).astype(float)
        )

    def test_probe_disagreement_formula(self):
        for h, q, c in _ENV:
            for shared, dependence in ((False, c**2), (True, c)):
                _, rate = _joint(h, q, c, shared)
                self.assertEqual(rate, 2 * q * (1 - q) * (1 - dependence))
        observed = laws()["rates"]
        self.assertEqual(observed.shape, (2, 2))
        np.testing.assert_allclose(
            observed, [[19 / 200 * (1 + 72 / 91), 19 / 200], [19 / 200, 19 / 200]]
        )

    def test_policy_stays_fixed_and_excludes_target(self):
        # With three or four peers, only zero mismatches favors the second
        # environment. Both peer counts occur in half the selections.
        result = laws()
        same = 1 - result["rates"]
        np.testing.assert_allclose(
            result["source"], (same**3 + same**4) / 2, atol=1e-14, rtol=0
        )
        self.assertGreater(result["source"][1, 0], 0.5)
        self.assertEqual(result["source"][1, 0], result["source"][1, 1])

    def test_likelihood_ties_share_mass(self):
        rate = Fraction(19, 200)
        self.assertEqual(_prefer_probe((rate, rate), Fraction(1, 3)), Fraction(1, 2))
