"""Checks for R1357–58."""

import unittest

import numpy as np
import rtm_trust_compatibility as study
import rtm_trust_compatibility_score as score


class CompatibilityChecks(unittest.TestCase):
    def test_independent(self):
        p = np.array([0.2, 0.8])
        self.assertAlmostEqual(study.factor([0.1, 0.9], p, p), 1.0)
        self.assertAlmostEqual(study.factor([1, 0], [1, 0], p), 3.0)
        self.assertAlmostEqual(study.factor([1, 0], [0, 1], p), 0.5)
        with self.assertRaises(AssertionError):
            study.factor(p, p, [0.0, 1.0])

    def test_prefix_and_prior_once(self):
        def run(delta):
            q = study.plan.blind.policies(delta)["posterior"]
            return study.forecast(
                np.array([3.0]),
                {
                    "weight": q,
                    "delta": delta,
                    "predictions": {
                        "force": np.ones_like(q),
                        "ignore": np.zeros_like(q),
                        "posterior": q,
                    },
                },
            )["forecasts"]

        d = np.zeros((1, 64))
        x = run(d)
        np.testing.assert_allclose(x["compat"], 0.75)
        d[:, 37] = np.log(2)
        y = run(d)
        for k in x:
            np.testing.assert_array_equal(
                np.array(y[k])[:, :37], np.array(x[k])[:, :37]
            )
        np.testing.assert_allclose(np.array(y["compat"])[:, 37:], 6 / 7)
        np.testing.assert_allclose(y["past"], 0.75)

    def test_grade_guard(self):
        y = np.ones((4, 32, 64))
        matched = np.tile(np.arange(32) % 2 == 1, (4, 1))
        neutral = 0.5 * y
        ref = {"force": y, "ignore": y, "posterior": neutral}
        paths = {k: neutral for k in ("neutral", "sqrt", "double", "past")}
        counts = np.full((2, 128), 1 / 128)

        def grade(x):
            return score.grade(y, matched, paths | {"compat": x}, ref, counts)

        self.assertTrue(grade(y)["pass"])
        x = y.copy()
        x[~matched] = 0.9
        self.assertFalse(grade(x)["pass"])
        with self.assertRaises(AssertionError):
            ref["posterior"] = y
            grade(y)
