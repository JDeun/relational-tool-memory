import unittest

import numpy as np
import rtm_trace_audit as audit
import rtm_trace_plan as p


class TracePlanTests(unittest.TestCase):
    def test_flat_off(self):
        x = np.full(10, 0.22)
        y = np.linspace(0.1, 0.7, 10)
        ab = p.calibrate(x, y)
        np.testing.assert_allclose(p.predict(x, ab), y.mean(), atol=1e-9)
        self.assertAlmostEqual(ab[0], 0)

    def test_calibration_does_not_depend_on_margin_units(self):
        x = np.array([-3.0, -1.0, 0.0, 1.0, 4.0])
        y = np.array([0.12, 0.26, 0.4, 0.52, 0.63])
        z = 7.5 * x - 2
        np.testing.assert_allclose(
            p.predict(x, p.calibrate(x, y)), p.predict(z, p.calibrate(z, y))
        )
        with self.assertRaises(ValueError):
            p.calibrate(x, y + 1)

    def test_causal_audit_fails_on_current_input(self):
        k = np.zeros((8, 24, 3), int)
        c = np.ones((8, 24, 2), int)
        self.assertEqual(
            0, audit.check_features(k, c, p.feed.encode(k, c), p.feed.encode)
        )
        with self.assertRaises(ValueError):
            audit.check_features(k, c, c, lambda k, c: c)

    def test_threshold(self):
        self.assertAlmostEqual(p.CUT * 4.60006561 + 0.65, 2.4)
