"""R5929-5930 schedule invariance and independent reversal accounting."""

import unittest

import numpy as np
import rtm_mirror_score as score
from test_concordance_policy import fixtures


class MirrorTest(unittest.TestCase):
    def test_with_real_alert_grid_and_arbitrary_role_predictions(self):
        p = np.random.default_rng(5929).uniform(size=(2, 3, 2, 48))
        p[:, 1, 1] = 1 - p[:, 1, 0]
        v, a, events = fixtures(p)
        r = score.plan.policy.evaluate(v, a, events)
        projected = score.mirror.transform(p)
        rebuilt = score.plan.policy.prepare(projected["prob"], a)
        np.testing.assert_array_equal(v["mask"], rebuilt["mask"])
        result = score.compute({**v, **projected}, a, {**r, **events})
        self.assertLess(result["maxError"], 1e-12)
        np.testing.assert_allclose(result["saving"][:, 1], 0, atol=1e-13)
        for j in range(3):
            score.replay.audit_selection(p[0, j], v["mask"][0, j, 0], a["grid"])
        mask = v["mask"][0, 0, 0].copy()
        mask[0, 0] = ~mask[0, 0]
        with self.assertRaises(ValueError):
            score.replay.audit_selection(p[0, 0], mask, a["grid"])

    def test_bias_can_be_helpful(self):
        # a=.95, b=.35. Enforcing complementarity lowers a to .80.
        a, b = 0.95, 0.35
        e, d = 0.8 - 1, 0.15
        for pi in (0.25, 0.5, 0.75):
            expected = score.decomposition(d, e, pi)
            accurate = (1 - pi) * ((a - 1) ** 2 - e**2) + pi * (b**2 - e**2)
            skip = ((1 - pi) * a + pi * b - (1 - pi)) ** 2 - ((1 - 2 * pi) * e) ** 2
            self.assertAlmostEqual(accurate, expected)
            self.assertAlmostEqual(skip, expected)
        self.assertLess(score.decomposition(d, e, 0.25), 0)
        self.assertAlmostEqual(score.decomposition(d, e, 0.5), d**2)
        with self.assertRaises(ValueError):
            score.decomposition(0.0, 0.0, 1.1)

    def test_invalid_forecast(self):
        for value in (-0.1, 1.1, np.nan):
            with self.assertRaises(ValueError):
                score.mirror.transform(np.full((2, 3, 2, 48), value))
