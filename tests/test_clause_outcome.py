import unittest

import numpy as np
import rtm_clause_verify as audit

x = audit.experiment
d = x.d


class Outcomes(unittest.TestCase):
    def test_lexical_design(self):
        weights = x.weights(d.policy.Q)
        np.testing.assert_allclose(weights.sum(-1), 1)
        np.testing.assert_allclose(weights[:2].mean(0), weights[2])
        np.testing.assert_allclose(weights[0, 3, :4, 2], [0.65, 0.05, 0.05, 0.65])
        for j in range(4):
            assignment = np.zeros((2, 9, 4, 96, 4, 4))
            assignment[:, :, :, j::4] = 1
            np.testing.assert_allclose(x.means(assignment, weights), 0.25)

    def test_calibration_isolation(self):
        rng = np.random.default_rng(5976)
        margins = rng.normal(size=(7, 2, 192))
        before = d.calibrated(margins)
        margins[:, :, np.argsort(d.feed.shuffle())[96:]] *= 99
        after = d.calibrated(margins)
        for k in ("scale", "validation"):
            np.testing.assert_array_equal(before[k], after[k])

    def test_end_to_end(self):
        rng = np.random.default_rng(5977)
        y = rng.normal(size=(3, 6, 192, 2, 2))
        y[2] = y[0]
        v = {
            "logits": y,
            "axes": rng.normal(size=(3, 192, 2)),
            "original": y[0, 3],
            "features": rng.normal(size=(192, 3)),
            "external": rng.normal(size=192),
        }
        z = d.compute(v)
        plan = {k: np.stack([a, a]) for k, a in z.items()}
        plan["q"] = d.policy.Q
        r = x.compute(plan)
        self.assertLess(audit.check(plan, r), 1e-12)
        r["status"][0, 0, 0, 0, 0, 0] ^= 1
        with self.assertRaises(ValueError):
            audit.check(plan, r)
